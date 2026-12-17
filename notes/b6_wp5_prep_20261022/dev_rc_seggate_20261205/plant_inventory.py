"""Publish one receipt per registered run. Snapshots with missing entries are never scoreable."""
import argparse
from collections import Counter
import json
from pathlib import Path

from plant_panel import LOCK, digest, prediction_path, read_tsv, write


def inspect(root, work, row):
    sp, arm = row["species"], row["arm"]
    rel = prediction_path(sp, arm)
    path = root / rel
    state = dict(
        species=sp, arm=arm, path=str(rel), state="waiting", sha256="", transcripts="", receipt=""
    )
    if not path.exists():
        return state
    state["state"] = "unverified"
    if path.resolve() != path.absolute():
        raise ValueError(f"Linked prediction: {rel}")
    if arm == "MP":
        report = path.parent / "tracks.json"
    elif arm in ("ANN", "HEL", "BR3", "GAL", "TIB"):
        report = work / "runtime" / f"{sp}_{arm}.tsv"
    else:
        report = path.parent.parent / "verified.json"
    if not report.is_file() or not report.stat().st_size:
        return state
    if report.suffix == ".tsv":
        fields = report.read_text().strip().split("\t")
        if len(fields) != 8 or fields[:2] != [sp, arm]:
            raise ValueError("Wrong external receipt")
        expected = fields[7]
        count = int(fields[4])
    else:
        d = json.loads(report.read_text())
        if d["species"] != sp or d["fasta"] != row["nuclear_fasta_sha256"]:
            raise ValueError("Wrong species or assembly")
        if arm == "MP":
            if d["mode"] != "protein" or len(d["sources"]) != 12:
                raise ValueError("Incomplete protein source")
            expected, count = d["gff"], d["unique"]
        else:
            if d["tool"] != path.parent.parent.name or d["code"] not in {
                "7bd66864a7c3374de7ec232ade007e963ec868ef94bb485aecca0b2365e3d767",
                "bb6c9a122f28b5c70268f68191cb6447c1e0f93c22f656b50848f97273685ff2",
            }:
                raise ValueError("Wrong merge source")
            if arm in ("TG_PROT", "TG_EV"):
                mp = root / "results" / sp / "MP" / "tracks.json"
                if not mp.exists():
                    return state
                if d["sources"]["protein"] != digest(mp):
                    raise ValueError("Protein evidence differs from the species-level projection")
                if arm == "TG_EV":
                    proxy = root / "tracks" / sp / "assembly_proxy" / "tracks.json"
                    if d["sources"]["assembly_proxy"] != digest(proxy):
                        raise ValueError("RNA evidence differs from the matched assembly")
            expected, count = d["results"][arm]["sha256"], d["results"][arm]["transcripts"]
    if not path.stat().st_size or digest(path) != expected or count < 0:
        raise ValueError(f"Changed prediction: {rel}")
    state.update(state="verified", sha256=expected, transcripts=count, receipt=digest(report))
    return state


def build(root, work, output):
    manifest = work / "manifest"
    if digest(manifest / "locked.sha256") != LOCK:
        raise ValueError("Manifest changed")
    for line in (manifest / "locked.sha256").read_text().splitlines():
        sha, name = line.split(None, 1)
        if digest(manifest / name) != sha:
            raise ValueError("Manifest member changed")
    plan = read_tsv(manifest / "runs.tsv")
    if len(plan) != 97 or len({r["run_id"] for r in plan}) != 97:
        raise ValueError("Unexpected run count")
    rows = [inspect(root, work, r) for r in plan]
    counts = Counter(r["state"] for r in rows)
    write(output, rows)
    print("PANEL_FROZEN" if counts["verified"] == 97 else "SNAPSHOT", counts, digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "work", "output"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
