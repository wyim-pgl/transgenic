"""Stage only the verified HMMER files, leaving every later BUSCO output absent."""
from pathlib import Path
import re
import shutil
import sys

from plant_hmmer_audit import PROFILES, SEARCH, digest, direct


def stage(root, idx, token, out):
    if idx not in range(4) or not re.fullmatch(r"\d+(?::[0-9a-f]{64}){4}", token):
        raise ValueError("Expected the audit ID and four verified search digests")
    root = root.resolve(strict=True)
    audit, *hashes = token.split(":")
    checked = direct(root / "search_audit" / f"{audit}_{idx}")
    job = f"6344683_{idx}"
    steps = direct(checked / "steps.tsv").read_text().splitlines()
    if [s.split("|")[1] for s in steps if s.startswith(job+"|")] != ["TIMEOUT"]:
        raise ValueError("Only a timed-out projection task can be recovered")
    cert = direct(checked / "search.sha256")
    if digest(cert) != hashes[idx]:
        raise ValueError("Unverified search receipt")
    original = direct(root / "protein_qc" / job / SEARCH)
    names = [p.stem for p in (root / "qtools/embryophyta_odb10/hmms").glob("*.hmm")]
    if len(names) != PROFILES or not all(re.fullmatch(r"\d+at3193", n) for n in names):
        raise ValueError("Unexpected profile set")
    allowed = {".checkpoint"} | {f"initial_run_results/{n}.out" for n in names}
    files = [s.split("  ") for s in cert.read_text().splitlines()]
    if len(files) != len(allowed) or {name for _,name in files} != allowed:
        raise ValueError("Unexpected or missing search outputs")
    (out/"result").mkdir()
    dest = out / SEARCH
    (dest/"initial_run_results").mkdir(parents=True)
    shutil.copyfile(cert, out/"verified_search.sha256")
    if digest(out/"verified_search.sha256") != hashes[idx]:
        raise ValueError("Search receipt changed during transfer")
    for sha, name in files:
        src = direct(original / name)
        if not src.is_file():
            raise ValueError(f"Not a regular file: {name}")
        shutil.copyfile(src, dest/name)
        if digest(dest/name) != sha:
            raise ValueError(f"Search output changed: {name}")
    print("STAGED_SEARCH_ONLY", job, PROFILES, hashes[idx])


if __name__ == "__main__":
    stage(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
