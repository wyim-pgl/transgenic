"""Fit on frozen train scores and select the student using only the registered dev set."""
from __future__ import annotations

import argparse
import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product, repeat
from pathlib import Path

import numpy as np

import _dag_cache_utils as CU
import dag_rank as rank
from dag_rank import DEV_SHA, DEV_EV_SHA
import diag_trackb_preflight as diagnostics
import rank_panel
import step2_dag_decoder as dag
from audit_ep4_phase_a import AN, DB, S4, rb

K_VALUES = (1, 3, 5)
STRENGTHS = (2.0, 8.0, 32.0)
CONFIG = dag.default_dag_config("de_novo")


def read_panel(bundle, cache, role):
    registered = {"train": (rank.PANEL_SHA, rank_panel.EVIDENCE_SHA, 2304), "dev": (DEV_SHA, DEV_EV_SHA, 102)}
    if role not in registered:
        raise ValueError("Only the registered train and dev sets are allowed in model selection")
    digest, ev_digest, n = registered[role]
    if CU.file_sha256(bundle) != digest:
        raise ValueError(f"Unregistered {role} data")
    meta = json.loads((cache / "meta.json").read_text())
    rank.check_encoders(meta)
    for field, value in dict(bundle_jsonl_sha256=digest, ev_npz_sha256=ev_digest, n_rows=n).items():
        if meta.get(field) != value:
            raise ValueError(f"{role} cache mismatch: {field}")
    with bundle.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != n or len({row["rn"] for row in rows}) != n:
        raise ValueError("Unexpected or repeated row IDs")
    return rows


def decode_row(row, root, use_teacher):
    seq = row["sequence"]
    filename = f"rn_{row['rn']}.npz"
    with np.load(root / "de_novo" / filename, allow_pickle=False) as z:
        pool = rank.propose(seq, z["seg_logits"], z["bnd_logits"], CONFIG, max(K_VALUES))
    teacher = None
    if use_teacher:
        with np.load(root / "evidence_on" / filename, allow_pickle=False) as z:
            seg, bnd = z["seg_logits"], z["bnd_logits"]
        rank.validate_logits(len(seq), seg, bnd)
        gsf, _ = dag.decode_window_dag(seq, seg, bnd, dag.default_dag_config("evidence_on"))
        teacher = S4.gsf_cds_structures(gsf, rb)[1]
    return pool, S4.gsf_cds_structures(row["gff"], rb)[1], teacher


def gate(candidate, baseline):
    overall, long = candidate["all"], candidate["tier_129024"]
    _, reasons = AN.check_prereg_gate(overall, baseline["all"], long, baseline["tier_129024"])
    if overall["tx_f1"] <= baseline["all"]["tx_f1"]:
        reasons.append("overall transcript F1")
    if long["tx_f1"] <= baseline["tier_129024"]["tx_f1"]:
        reasons.append("129k transcript F1")
    if overall["ref_hits"] < 113 or overall["emp_fp"] > 2:
        reasons.append("reference hits or empty specificity")
    if candidate["ex1_exact"] < 10 or candidate["short_exact"] < 1:
        reasons.append("single-exon or short transcript recovery")
    return reasons


def coverage(examples):
    counts = {"reference": 0, "selected": 0}
    for k in K_VALUES:
        counts[f"k{k}"] = dict(candidates=0, exact=0)
    for pool, gold, _ in examples:
        counts["reference"] += len(gold)
        calls = rank.render_baseline(pool, CONFIG)[0]
        counts["selected"] += len(gold & S4.gsf_cds_structures(calls, rb)[1])
        for k in K_VALUES:
            available = {c.key for c in pool if c.rank <= k}
            counts[f"k{k}"]["candidates"] += len(available)
            counts[f"k{k}"]["exact"] += len(gold & available)
    return counts


def evaluate(rows, examples, ranker=None):
    def calls():
        for pool, gold, _ in examples:
            original, _ = rank.render_baseline(pool, CONFIG)
            gsf = original
            if ranker is not None:
                gsf, _ = dag.render_genes([c.gene for c in ranker.pick(pool)], CONFIG)
            yield gold, original, gsf
    return score_predictions(rows, calls())


def score_predictions(rows, calls):
    decoded = []
    short = single = 0
    for row, (gold, original, gsf) in zip(rows, calls, strict=True):
        old = gold & S4.gsf_cds_structures(original, rb)[1]
        new = gold & S4.gsf_cds_structures(gsf, rb)[1]
        decoded.append({"gff": row["gff"], "gsf": gsf, "length": len(row["sequence"]),
                        "gained": len(new - old), "lost": len(old - new)})
        a, b, _ = diagnostics._count_tx_strata_hits(gsf, DB.extract_tx_cds_list(row["gff"]))
        short += a
        single += b

    def metrics(subset):
        sc = AN.score_rows_detailed(subset, AN._gsf_pred_fn(lambda r: r["gsf"]))
        sc["gained_exact"] = sum(r["gained"] for r in subset)
        sc["lost_exact"] = sum(r["lost"] for r in subset)
        return sc

    report = {"all": metrics(decoded), "ex1_exact": single, "short_exact": short}
    for n in sorted({r["length"] for r in decoded}):
        report[f"tier_{n}"] = metrics([r for r in decoded if r["length"] == n])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--train-cache", type=Path, required=True)
    ap.add_argument("--train-evidence", type=Path, required=True)
    ap.add_argument("--dev-jsonl", type=Path, required=True)
    ap.add_argument("--dev-cache", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    train = read_panel(args.train_jsonl, args.train_cache, "train")
    dev = read_panel(args.dev_jsonl, args.dev_cache, "dev")
    rank_panel.check_disjoint(train, dev)
    if CU.file_sha256(args.train_evidence) != rank_panel.EVIDENCE_SHA:
        raise ValueError("Unregistered training evidence")
    with np.load(args.train_evidence, allow_pickle=False) as z:
        has_evidence = set(map(int, z["rns"][np.diff(z["tr_ptr"]) > 0]))
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        examples = []
        flags = (r["rn"] in has_evidence for r in train)
        for ex in workers.map(decode_row, train, repeat(args.train_cache), flags, chunksize=4):
            examples.append(ex)
            if len(examples) % 128 == 0:
                print(f"Train {len(examples)}/{len(train)}", flush=True)
        dev_examples = list(workers.map(decode_row, dev, repeat(args.dev_cache), repeat(False)))
    baseline = evaluate(dev, dev_examples)
    if abs(baseline["all"]["tx_f1"] - 110 / 356) > 1e-10 or baseline["all"]["ref_hits"] != 113:
        raise ValueError("Ep4 dev parity failed")
    report = dict(baseline=baseline, dev_coverage=coverage(dev_examples), train_coverage=coverage(examples),
                  train_rows=len(train), teacher_rows=sum(e[2] is not None for e in examples),
                  train_sha256=rank.PANEL_SHA, dev_sha256=DEV_SHA, encoders=rank.FROZEN_ENCODERS,
                  decoder=dataclasses.asdict(CONFIG), trials=[], fits={})
    winner = None
    best = None
    for mix in (0.0, 0.25):
        model = rank.fit(examples, mix)
        report["fits"][str(mix)] = dataclasses.asdict(model)
        for k, strength, strategy in product(K_VALUES, STRENGTHS, ("anchors", "global")):
            ranker = rank.Ranker(model, k, strength, strategy)
            result = evaluate(dev, dev_examples, ranker)
            reasons = gate(result, baseline)
            trial = dict(teacher_weight=mix, k=k, strength=strength, selection=strategy, metrics=result,
                         rejected_by=reasons, reaches_032=result["all"]["tx_f1"] >= 0.320)
            report["trials"].append(trial)
            key = result["all"]["tx_f1"], result["tier_129024"]["tx_f1"], -result["all"]["emp_fp"]
            if not reasons and (best is None or key > best):
                best = key
                winner = dict(ranker=ranker.to_dict(), trial=trial, train_sha256=rank.PANEL_SHA, dev_sha256=DEV_SHA,
                              encoders=rank.FROZEN_ENCODERS, config=dataclasses.asdict(CONFIG))
            print(mix, k, strength, strategy, key, reasons, flush=True)
    report["winner"] = winner
    if winner is not None:
        CU.write_json_atomic(args.out_dir / "winner.json", winner)
    CU.write_json_atomic(args.out_dir / "dev_report.json", report)
    print("RANKING_PILOT_DONE", "PASS" if winner else "NO_ELIGIBLE_MODEL", flush=True)


if __name__ == "__main__":
    main()
