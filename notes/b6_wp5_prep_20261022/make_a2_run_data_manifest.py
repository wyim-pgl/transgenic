#!/usr/bin/env python3
"""Build the A2 run-data manifest (B6 and C2 bridge runs): which data each run trained on, bound by sha256.

Inputs (copied read-only from DeltaAI / pronghorn into IN_DIR beforehand; see A2_RUN_DATA_MANIFEST.md):
  run_config_B6.json, run_config_C2.json     runs/b6_a2_bridge/<arm>/run_config_b6.json
  data_order_B6.txt, data_order_C2.txt       runs/b6_a2_bridge/<arm>/data_order.jsonl + `sha256sum run_config_b6.json`
  bindings_raw.txt                           b6_prep_20260925/bindings/train_v1.deltaai.json (+ directory listing)
  vr_raw.txt                                 `sha256sum bindings/*` + train_v1.deltaai.verify_record.json
  train_v1.pronghorn.json                    pronghorn-path bindings of the same inputs
  c0_prov_hashes.txt                         "<sha256> <path>" of every pronghorn c0 PROVENANCE.txt
  prov/<abs path>                            copies of those PROVENANCE.txt files
usage: make_a2_run_data_manifest.py IN_DIR OUT_JSON
"""
import hashlib
import json
import sys
from pathlib import Path

DELTA_RUNS = "/work/nvme/bilv/wcyim/transgenic/runs/b6_a2_bridge"
DELTA_BINDINGS = "/work/nvme/bilv/wcyim/transgenic/b6_prep_20260925/bindings"
# b6_runtime.py:127-128 at repo_b6_a2_a4b37ca (SOURCE_COMMIT a4b37ca63a1f...): ArmPreset(name, tracks, chains, budget, dataset_arm, evidence)
ARM_PRESETS = {
    "B6": {"tracks": "draw", "chains": "draw", "budget": "full", "dataset_arm": "B6", "evidence": "on"},
    "C2": {"tracks": "zero", "chains": "masked", "budget": "full", "dataset_arm": "C2", "evidence": "off"},
}
JOBS = {  # sacct, observed 2026-11-02 18:41 CST
    "B6": [{"job": 3459748, "span": "4099->8199", "state": "COMPLETED 0:0", "elapsed": "23:46:17", "gpu_h": 95.09},
           {"job": 3480041, "span": "8199->16398", "state": "COMPLETED 0:0", "elapsed": "1-21:35:27", "gpu_h": 182.36}],
    "C2": [{"job": 3469437, "span": "4099->8199", "state": "COMPLETED 0:0", "elapsed": "23:51:51", "gpu_h": 95.46}],
}


def json_after_listing(text):
    return json.loads(text[text.index("{"):])


def read_data_order(path):
    rows, config_sha = [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
        elif line.strip():
            config_sha = line.split()[0]
    return rows, config_sha


def binding_of(run_config):
    return {k[len("binding."):]: v for k, v in run_config.items() if k.startswith("binding.")}


def provenance_summary(path):
    fields = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition("\t")
        fields[key] = value
    inputs = json.loads(fields.get("inputs", "{}"))
    alignments = sorted(k[len("alignment:"):] for k in inputs if k.startswith("alignment:"))
    return {"date": fields.get("date"), "source": json.loads(fields["source"]) if "source" in fields else None,
            "n_alignment_inputs": len(alignments), "alignment_inputs": alignments,
            "n_role_rows": len(json.loads(fields.get("role_rows", "[]"))),
            "n_excluded_role_rows": len(json.loads(fields.get("excluded_role_rows", "[]"))),
            "c0_output_sha256": fields.get("output_sha256")}


def main(in_dir, out_json):
    d = Path(in_dir)
    configs = {a: json.loads((d / f"run_config_{a}.json").read_text()) for a in ARM_PRESETS}
    diff = sorted(k for k in set(configs["B6"]) | set(configs["C2"]) if configs["B6"].get(k) != configs["C2"].get(k))
    assert diff == ["arm"], f"B6 and C2 configs differ beyond arm: {diff}"
    binding = binding_of(configs["B6"])
    verify_text = (d / "vr_raw.txt").read_text()
    verify = json_after_listing(verify_text)
    listing = {line.split()[1]: line.split()[0] for line in verify_text.splitlines() if len(line.split()) == 2
               and len(line.split()[0]) == 64}
    for k, v in verify.items():  # the run binding is the verified record (spec is the record's own input spec)
        if k != "spec":
            assert binding.get(k) == v, f"run binding differs from verify record at {k}"
    h2p = {}
    for line in (d / "c0_prov_hashes.txt").read_text().splitlines():
        sha, path = line.split()
        h2p.setdefault(sha, []).append(path)
    c0 = {}
    for key, sha in sorted(binding["provenance"].items()):
        if not key.startswith("c0:"):
            continue
        paths = h2p.get(sha, [])
        assert len(paths) == 1, f"{key}: {len(paths)} pronghorn files with sha {sha}"
        local = d / "prov" / paths[0].lstrip("/")
        assert hashlib.sha256(local.read_bytes()).hexdigest() == sha, f"{key}: copied file changed"
        c0[key[3:].replace(".PROVENANCE.txt", "")] = {"provenance_sha256": sha, "pronghorn_path": paths[0],
                                                       **provenance_summary(local)}
    runs = {}
    for arm in ARM_PRESETS:
        order, config_sha = read_data_order(d / f"data_order_{arm}.txt")
        runs[arm] = {"run_dir_deltaai": f"{DELTA_RUNS}/{arm}", "run_config_sha256": config_sha,
                     "arm_preset": ARM_PRESETS[arm], "jobs": JOBS[arm],
                     "data_order": [{"epoch": r["epoch"], "n_rows": r["n_rows"],
                                     "first1000_sha256": r["first1000_sha256"]} for r in order]}
    common = {e["epoch"] for e in runs["C2"]["data_order"]}
    same_order = all(b["first1000_sha256"] == c["first1000_sha256"]
                     for b in runs["B6"]["data_order"] for c in runs["C2"]["data_order"]
                     if b["epoch"] == c["epoch"] and b["epoch"] in common)
    manifest = {
        "schema": "a2-run-data-manifest-v1",
        "built_by": "notes/b6_wp5_prep_20261022/make_a2_run_data_manifest.py",
        "answer": {
            "B6": "trained on the real 9-species corpus with real evidence tracks (EST/ONT/PacBio/protein) ON",
            "C2": "same corpus, same labels, same data order and recipe; evidence tracks zeroed and chains masked "
                  "(evidence-OFF control). B6 - C2 measures the effect of evidence.",
            "config_difference_B6_vs_C2": diff,
            "data_order_identical_on_shared_epochs": same_order,
        },
        "runs": runs,
        "shared_inputs": {
            "verify_record": {"path_deltaai": f"{DELTA_BINDINGS}/train_v1.deltaai.verify_record.json",
                              "sha256": listing.get("train_v1.deltaai.verify_record.json"),
                              "record_sha256": verify["record_sha256"],
                              "note": "written by the verify_inputs job, which re-hashed every input inside a job"},
            "bindings_deltaai": {"path": f"{DELTA_BINDINGS}/train_v1.deltaai.json",
                                 "sha256": listing.get("train_v1.deltaai.json"),
                                 "paths": json_after_listing((d / "bindings_raw.txt").read_text()[:(d / "bindings_raw.txt").read_text().rfind("}") + 1])},
            "bindings_pronghorn": {"sha256": listing.get("train_v1.pronghorn.json"),
                                   "paths": json.loads((d / "train_v1.pronghorn.json").read_text())},
            "sha256": {k: binding[k] for k in ("corpus_sha256", "evidence_sha256", "cache_manifest_sha256",
                                                "roles_sha256", "base_sha256", "chain_spec_sha256",
                                                "track_spec_sha256", "aug_spec_sha256")},
            "freeze_sha256": binding["provenance"]["freeze"],
            "reference_sha256": binding["reference_sha256"],
            "interval_manifest_sha256": binding["interval_manifest_sha256"],
            "coverage": binding["coverage"],
            "molecules_by_species": {s: {"molecules": e["molecules"],
                                         "by_source": {k: v["molecules"] for k, v in e["by_source"].items()}}
                                     for s, e in binding["exhaustiveness"].items()},
            "evlabel": binding["evlabel"],
        },
        "c0_evidence_provenance": c0,
        "checks": {"c0_provenance_matched": f"{len(c0)}/28 by sha256 to pronghorn files",
                   "run_binding_equals_verify_record": True,
                   "B6_C2_config_identical_except_arm": True},
    }
    Path(out_json).write_text(json.dumps(manifest, indent=1, sort_keys=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
