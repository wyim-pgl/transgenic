"""Confirmation on two existing benchmarks, with no threshold selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path

import boundary_inputs as bi
import eval_ep4_precision as ep
from ep4_precision import CU, det, pilot, read_frozen

POLICY = "336068f329de52344126eba46259c469052869aa4eb22b8ea812ea64f60b244c"
SETS = {
    "valid240": (240, "34bb7577527efd457c961fb071862f9dd5961a5bb73279ead4b63735089bafea"),
    "cohort180": (180, "149ece8baf6f8e9fd2ccf5096dfddb2bb3d14e237dad47ff19b6a0c4e89ebae9"),
}


class Consensus:
    def __init__(self, previous, updated):
        self.previous = previous
        self.updated = updated

    def pick(self, pool):
        keys = {c.key for c in self.updated.pick(pool)}
        return [c for c in self.previous.pick(pool) if c.key in keys]


def models(previous, policy_path, cache):
    k5, detector, decision = read_frozen(previous, cache)
    return k5, Consensus(det.Additions(detector, decision), ep.policy(policy_path, POLICY, detector))


def passes(base, combined):
    return (combined["tx_f1"] > base["tx_f1"] and combined["ref_hits"] > base["ref_hits"]
            and combined["emp_fp"] <= base["emp_fp"] and combined["bp_p"] >= base["bp_p"] - .025
            and combined["bp_f1"] >= base["bp_f1"] - .005)


def confirmed(record):
    return (record["policy_sha256"] == POLICY and record["detector_sha256"] == ep.DETECTOR_SHA
            and record["k5_sha256"] == det.FROZEN and set(record["results"]) == set(SETS)
            and all(r["passed"] is True and r["source_sha256"] == bi.PANELS[k][1]
                    for k,r in record["results"].items()))


def evaluate(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    training = pilot.read_panel(args.previous / "input/train.jsonl",
                                args.previous / "train_predictions/ensemble", "train")
    results = {}
    with ProcessPoolExecutor(4) as workers:
        for tag, (n, ev) in SETS.items():
            rows = bi.panel(args.a2, tag)
            cache = args.base / (tag + "_ens_cache")
            meta = json.loads((cache / "meta.json").read_text())
            if (meta["bundle_jsonl_sha256"] != bi.PANELS[tag][1] or meta["ev_npz_sha256"] != ev
                    or meta["n_rows"] != n or len(rows) != n or len({r["rn"] for r in rows}) != n):
                raise ValueError(f"Unexpected input for {tag}")
            bi.rank_panel.check_disjoint(training, rows)
            k5, agreement = models(args.previous, args.policy, cache)
            examples = list(workers.map(det.decode, rows, repeat(cache), repeat(k5), chunksize=2))
            base = pilot.evaluate(rows, examples)
            combined = pilot.evaluate(rows, examples, agreement)
            extra = ep.addition_stats(examples, agreement)
            a, b = base["all"], combined["all"]
            if (b["lost_exact"] or b["gained_exact"] != extra["exact"]
                    or b["pred_genes"] != a["pred_genes"] + extra["added"]):
                raise ValueError("Original or additional predictions changed")
            results[tag] = dict(k5=base, consensus=combined, additions=extra, passed=passes(a,b),
                                source_sha256=meta["bundle_jsonl_sha256"])
            print(tag, a["tx_f1"], b["tx_f1"], a["ref_hits"], b["ref_hits"], extra, flush=True)
    record = dict(policy_sha256=POLICY, k5_sha256=det.FROZEN, detector_sha256=ep.DETECTOR_SHA,
                  results=results)
    record["eligible"] = confirmed(record)
    CU.write_json_atomic(args.out, record)
    print("CONSENSUS_DONE", record["eligible"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("a2", "base", "previous", "policy", "out"):
        ap.add_argument("--"+flag, type=Path, required=True)
    evaluate(ap.parse_args())
