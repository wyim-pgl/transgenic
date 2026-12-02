"""Step 1 (2A): Teacher-forced digit resolution under b6_denovo vs b6_evidence on STEP1_COHORT_180 (epoch_22, 0 DeltaAI GPU-h)."""
import collections
import json
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
import decision_audit_ckpt as A


def make_w_local(row):
    D = A.import_src().D
    return D.Window(
        locus_id=row["locus_id"],
        chrom=row["locus_id"],
        strand="+",
        gene_start0=0,
        gene_end0=len(row["sequence"]),
        ws=0,
        we=len(row["sequence"]),
        dna_sha256=D.sha256_bytes(row["sequence"].encode()),
    )


def dedup_stratum(row):
    if row["n_chains"] > 0:
        return "with_chains"
    if row["tracks_nonzero_bp"] > 0:
        return "tracks_only"
    return "no_evidence"


def agg_stats(items):
    out = {}
    for kind in ("novel", "copy"):
        for fe in (1, 2, 3):
            sub = [x for x in items if x["kind"] == kind and x["fe"] == fe]
            if not sub:
                continue
            out[f"{kind}_fe{fe}"] = {
                "n": len(sub),
                "denovo_acc": sum(x["dn_hit"] for x in sub) / len(sub),
                "evidence_acc": sum(x["ev_hit"] for x in sub) / len(sub),
                "denovo_mean_nll": float(np.mean([x["dn_nll"] for x in sub])),
                "evidence_mean_nll": float(np.mean([x["ev_nll"] for x in sub])),
                "mean_delta_nll": float(np.mean([x["dn_nll"] - x["ev_nll"] for x in sub])),
                "frac_ev_better_nll": sum(1 for x in sub if x["ev_nll"] < x["dn_nll"]) / len(sub),
                "denovo_frac_0_9": sum(1 for x in sub if x["dn_pred"] in (0, 9)) / len(sub),
                "evidence_frac_0_9": sum(1 for x in sub if x["ev_pred"] in (0, 9)) / len(sub),
            }
    return out


def main():
    base = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201")
    cohort180 = [json.loads(l) for l in open(base / "cohort180.jsonl") if l.strip()]
    assert len(cohort180) == 180, len(cohort180)

    # Re-verify 0 / 60 overlap with COHORT_E12 directly on pgl-gpu
    e12 = A.load_cohort(
        "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json",
        "bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98",
    )
    P = A.import_src()
    e12_wins, _, e12_meta, _ = A.setup(P, e12)
    e12_ids = {w["locus_id"] for w in e12["windows"]}
    e12_coords = collections.defaultdict(list)
    for w in e12_wins:
        if w.locus_id in e12_ids:
            sp = e12_meta[w.locus_id]["species"]
            e12_coords[(sp, w.chrom)].append((w.ws, w.we, w.locus_id))
    assert sum(len(v) for v in e12_coords.values()) == 60

    overlaps = []
    for row in cohort180:
        for ws2, we2, lid in e12_coords.get((row["species"], row["chromosome"]), ()):
            if row["start"] < we2 and ws2 < row["fin"]:
                overlaps.append((row["locus_id"], lid))
    assert not overlaps, f"Overlap with COHORT_E12 detected: {overlaps}"
    print("VERIFIED: 0 / 60 overlap with COHORT_E12", flush=True)

    # Write FASTA for Helixer
    with open(base / "step1_180.fa", "w") as fh:
        for row in cohort180:
            seq = row["sequence"]
            assert len(seq) == 30720
            fh.write(f">{row['locus_id']}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i:i + 80] + "\n")

    # Load epoch_22 model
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
    torch = env.torch
    b6_dataset = env.D._mod("transgenic.datasets.b6_dataset")
    tok_label = b6_dataset.gff_label_tokenizer("v3")
    DIG = [env.vocab[d] for d in "0123456789"]
    digset = set(DIG)
    env.load_model()

    npz = np.load(base / "evidence180.npz", allow_pickle=False)
    items = []
    nondigit_dn = [0, 0]
    nondigit_ev = [0, 0]

    for idx_w, row in enumerate(cohort180):
        rn = row["rn"]
        ids, att = env.D.encode_window(row["sequence"], env.enc)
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

        in_ev = {k: v.to(env.dev) for k, v in t_ev.items() if k in env.rt.MODEL_KEYS and v is not None}
        in_dn = {k: v.to(env.dev) for k, v in t_dn.items() if k in env.rt.MODEL_KEYS and v is not None}

        lab = np.asarray(tok_label(row["gff"]), np.int64)
        L = torch.tensor(lab, device=env.dev)[None]
        dec = torch.cat([torch.tensor([[env.E]], device=env.dev), L[:, :-1]], 1)

        with torch.inference_mode():
            lg_dn = env.model(**in_dn, decoder_input_ids=dec).logits[0].float().double().cpu().numpy()
            lg_ev = env.model(**in_ev, decoder_input_ids=dec).logits[0].float().double().cpu().numpy()

        am_dn = lg_dn.argmax(-1)
        am_ev = lg_ev.argmax(-1)
        for j in range(len(lab)):
            if lab[j] not in digset:
                nondigit_dn[0] += int(am_dn[j] == lab[j]); nondigit_dn[1] += 1
                nondigit_ev[0] += int(am_ev[j] == lab[j]); nondigit_ev[1] += 1

        st = dedup_stratum(row)
        seen = set()
        i = 0
        n = len(lab)
        while i < n:
            if lab[i] in digset:
                j = i
                while j < n and lab[j] in digset:
                    j += 1
                num = "".join(str(DIG.index(lab[k])) for k in range(i, j))
                kind = "copy" if num in seen else "novel"
                seen.add(num)
                for k in range(i, j):
                    fe = j - k
                    if fe <= 3:
                        true_d = DIG.index(lab[k])
                        z_dn = lg_dn[k, DIG]
                        p_dn = np.exp(z_dn - np.logaddexp.reduce(z_dn))
                        z_ev = lg_ev[k, DIG]
                        p_ev = np.exp(z_ev - np.logaddexp.reduce(z_ev))
                        items.append({
                            "locus": row["locus_id"],
                            "species": row["species"],
                            "stratum": st,
                            "exact_fasta": bool(row["exact_fasta"]),
                            "kind": kind,
                            "fe": fe,
                            "true": true_d,
                            "dn_pred": int(p_dn.argmax()),
                            "ev_pred": int(p_ev.argmax()),
                            "dn_hit": int(int(p_dn.argmax()) == true_d),
                            "ev_hit": int(int(p_ev.argmax()) == true_d),
                            "dn_nll": float(-math.log(max(float(p_dn[true_d]), 1e-300))),
                            "ev_nll": float(-math.log(max(float(p_ev[true_d]), 1e-300))),
                        })
                i = j
            else:
                i += 1
        torch.cuda.empty_cache()
        if (idx_w + 1) % 30 == 0:
            print(f"TF-digits {idx_w + 1}/180", flush=True)

    summary = {
        "n_windows": len(cohort180),
        "e12_overlap_count": len(overlaps),
        "nondigit_acc": {
            "denovo": nondigit_dn[0] / nondigit_dn[1],
            "evidence": nondigit_ev[0] / nondigit_ev[1],
            "n": nondigit_dn[1],
        },
        "overall": agg_stats(items),
        "exact_fasta_subset": agg_stats([x for x in items if x["exact_fasta"]]),
        "by_stratum": {
            st: agg_stats([x for x in items if x["stratum"] == st])
            for st in ("with_chains", "tracks_only", "no_evidence")
        },
        "by_species": {
            sp: agg_stats([x for x in items if x["species"] == sp])
            for sp in sorted({r["species"] for r in cohort180})
        },
    }
    (base / "tf_digits_180_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("DONE_TF_DIGITS_180", json.dumps(summary["overall"].get("novel_fe1")), flush=True)


if __name__ == "__main__":
    main()
