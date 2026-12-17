"""Temporary, per-window Hyena reuse for one single-threaded, inference-only worker."""
from contextlib import contextmanager


@contextmanager
def shared_dna(model):
    import torch

    encoder = model.base.get_encoder().hyena
    if model.training or not torch.is_inference_mode_enabled() or "forward" in vars(encoder):
        raise ValueError("Expected an unmodified encoder in inference mode")
    original = encoder.forward
    cache = []

    def either_strand(ids):
        for key, out in cache:
            if key.dtype == ids.dtype and key.device == ids.device and torch.equal(key, ids):
                return out
        if len(cache) == 2:
            raise ValueError("More than two DNA sequences in one paired window")
        out = original(ids)
        cache.append((ids.clone(), out))
        return out

    # The frozen encoder adds evidence out of place after this call (modeling_HyenaTransgenic.py).
    encoder.forward = either_strand
    try:
        yield
    finally:
        del encoder.forward
        cache.clear()


def paired_logits(dna, model, ctx, spec, seq, rn, lookup, verify=False):
    def single(arm):
        result = dna.cache.oof.RE.encode_fwd_rc_logits(
            model,
            ctx,
            seq,
            rn,
            lookup[arm],
            spec,
            is_denovo=False,
            model_len=len(seq),
            w_rc=0.25,
            max_bnd_boost=0.15,
        )
        dna.rank.validate_logits(len(seq), *result)
        return result

    with shared_dna(model):
        paired = {arm: single(arm) for arm in ("TG_PROT", "TG_EV")}
    if verify:
        for arm, values in paired.items():
            if any(
                a.dtype != b.dtype or a.tobytes() != b.tobytes()
                for a, b in zip(values, single(arm), strict=True)
            ):
                raise ValueError(f"Nonidentical {arm} logits in window {rn}")
    return paired
