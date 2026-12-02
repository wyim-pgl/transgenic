"""Step 1 (2C): Resumable beam-2 constrained decode (P, txnum-v1) under b6_denovo & b6_evidence on STEP1_COHORT_180."""
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
import decision_audit_ckpt as A


def dedup_isoforms_gsf(gsf_decoded, gc, norm_mod):
    """Deduplicate identical transcript plans per gene block (preserving order) and normalize_v3."""
    blocks = gc.split_v3(gsf_decoded)
    new_blocks = []
    changed = False
    for blk in blocks:
        fstr, sep, tstr = blk.partition(">")
        if not sep:
            new_blocks.append(blk)
            continue
        txs = tstr.split(";")
        seen = set()
        kept = []
        for t in txs:
            key = frozenset(t.split("|"))
            if key not in seen:
                seen.add(key)
                kept.append(t)
            else:
                changed = True
        new_blocks.append(fstr + ">" + ";".join(kept))
    if not changed:
        return None
    joined = gc.GENE_SEP.join(new_blocks)
    return norm_mod.normalize_v3(joined)


def run_one_arm(env, D, gc, norm_mod, t_in, w_local, arm_label):
    torch = env.torch
    from transformers import GenerationConfig, LogitsProcessorList

    t = {k: v.to(env.dev) for k, v in t_in.items() if k in env.rt.MODEL_KEYS and v is not None}
    proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
    t0 = time.time()
    with torch.inference_mode():
        out = env.model.generate(
            t["input_ids"],
            attention_mask=t["attention_mask"],
            evidence_tracks=t["evidence_tracks"],
            chain_idx=t["chain_idx"],
            chain_feat=t["chain_feat"],
            chain_mask=t["chain_mask"],
            decoder_input_ids=torch.tensor([[env.E]], device=env.dev),
            decoder_start_token_id=env.E,
            num_beams=2,
            do_sample=False,
            use_cache=True,
            max_length=D.GENERATION["max_length"],
            generation_config=GenerationConfig(),
            num_return_sequences=1,
            eos_token_id=env.E,
            pad_token_id=env.vocab["<pad>"],
            logits_processor=LogitsProcessorList([proc]),
            return_dict_in_generate=True,
            output_scores=False,
        )
    secs = round(time.time() - t0, 2)
    raw = out.sequences[0].cpu().tolist()
    while len(raw) > 1 and raw[-1] == env.vocab["<pad>"]:
        raw = raw[:-1]
    torch.cuda.empty_cache()

    out_raw, gff_txt, wp5_st, reason = D.window_outputs(raw, env.gff, w_local, arm_label, 30720, grammar="txnum-v1")
    if wp5_st == "ok":
        status = "empty" if out_raw["gsf"] == "<empty>" else "non-empty-valid"
    else:
        status = "invalid"

    dedup_rec = {"rescued": False, "gsf_normalized": None, "reason": None}
    if status == "invalid" and reason and "duplicate isoforms" in reason and out_raw.get("gsf_decoded"):
        try:
            dgsf = dedup_isoforms_gsf(out_raw["gsf_decoded"], gc, norm_mod)
            if dgsf:
                D.gsf_gff(dgsf, w_local.chrom, 0, f"{arm_label}_dedup.{w_local.locus_id}", f"arm={arm_label}_dedup", 30720)
                dedup_rec = {"rescued": True, "gsf_normalized": dgsf, "reason": None}
        except Exception as exc:
            dedup_rec = {"rescued": False, "gsf_normalized": None, "reason": f"{type(exc).__name__}: {exc}"}

    return {
        "n_tokens": len(raw),
        "secs": secs,
        "status": status,
        "wp5_status": wp5_st,
        "reason": reason,
        "gsf_normalized": out_raw["gsf"],
        "gsf_decoded": out_raw.get("gsf_decoded"),
        "dedup_tx": dedup_rec,
    }


def main():
    base = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201")
    cohort180 = [json.loads(l) for l in open(base / "cohort180.jsonl") if l.strip()]
    assert len(cohort180) == 180

    rec_path = base / "decode_180.records.jsonl"
    done_rns = set()
    if rec_path.exists():
        for line in open(rec_path):
            if line.strip():
                done_rns.add(json.loads(line)["rn"])
    print(f"Resuming decode_180: {len(done_rns)}/180 already done", flush=True)

    P = A.import_src()
    D = P.D
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}
    env = A.Env(
        P,
        {
            "dir": ckdir / "epoch_22",
            "meta": H["epoch_22/meta.json"],
            "model": H["epoch_22/model.safetensors"],
            "comp": H["step_45094/meta.json"],
        },
        "cuda:0",
    )
    b6_dataset = D._mod("transgenic.datasets.b6_dataset")
    gc = D._mod("transgenic.utils.gsf_contract")
    norm_mod = D._mod("transgenic.utils.gsf_txnum_normalize")
    env.load_model()

    npz = np.load(base / "evidence180.npz", allow_pickle=False)
    t_start = time.time()
    with open(rec_path, "a") as fh:
        for idx_w, row in enumerate(cohort180):
            rn = row["rn"]
            if rn in done_rns:
                continue
            w_local = D.Window(
                locus_id=row["locus_id"],
                chrom=row["locus_id"],
                strand="+",
                gene_start0=0,
                gene_end0=30720,
                ws=0,
                we=30720,
                dna_sha256=D.sha256_bytes(row["sequence"].encode()),
            )
            ids, att = D.encode_window(row["sequence"], env.enc)
            sample = {
                "input_ids": np.asarray(ids, np.int64),
                "attention_mask": np.asarray(att, bool),
                "evidence_tracks": npz[f"{rn}_tracks"],
                "labels": None,
                "chain_pos": npz[f"{rn}_chain_pos"],
                "chain_feat": npz[f"{rn}_chain_feat"],
                "chain_mask": npz[f"{rn}_chain_mask"],
                "meta": row["meta"],
            }
            t_ev = b6_dataset.b6_collate_fn_torch([sample])
            env.rt.validate_b6_batch(t_ev, with_labels=False)
            t_dn = env.rt.de_novo_view(t_ev)

            res_dn = run_one_arm(env, D, gc, norm_mod, t_dn, w_local, "b6_denovo")
            res_ev = run_one_arm(env, D, gc, norm_mod, t_ev, w_local, "b6_evidence")

            rec = {
                "rn": rn,
                "locus_id": row["locus_id"],
                "species": row["species"],
                "exact_fasta": bool(row["exact_fasta"]),
                "n_chains": row["n_chains"],
                "tracks_nonzero_bp": row["tracks_nonzero_bp"],
                "b6_denovo": res_dn,
                "b6_evidence": res_ev,
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done_rns.add(rn)
            print(
                f"[{len(done_rns)}/180] {row['locus_id']} ({row['species']}, ch={row['n_chains']}) "
                f"dn={res_dn['status']}({res_dn['secs']}s) ev={res_ev['status']}({res_ev['secs']}s)",
                flush=True,
            )

    done_info = {
        "n_windows": len(done_rns),
        "elapsed_secs": round(time.time() - t_start, 2),
        "records_file": str(rec_path),
    }
    (base / "DECODE_180_DONE.json").write_text(json.dumps(done_info, indent=1) + "\n")
    print("DECODE_180_COMPLETE", json.dumps(done_info), flush=True)


if __name__ == "__main__":
    main()
