"""Audit the completed search stage, without importing BUSCO's downstream work."""
from array import array
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

REGISTER = "3037130383418406efed076f17271ce1d87042efbca1e4d130cce1538624ead5"
PROFILES = 1614
SEARCH = Path("result/run_embryophyta_odb10/hmmer_output")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            sha.update(data)
    return sha.hexdigest()


def command(name):
    return (f"hmmsearch --domtblout /out/{SEARCH}/initial_run_results/{name}.out "
            f"--cpu 1 /embryophyta_odb10/hmms/{name}.hmm /query.pep")


def verify(path, name, size, lengths):
    meta = {}
    sha = hashlib.sha256()
    count = 0
    done = False
    with path.open("rb") as stream:
        for line in stream:
            if done:
                raise ValueError(f"Unexpected data after completion in {name}")
            sha.update(line)
            if line.startswith(b"#"):
                if line.strip() == b"# [ok]":
                    done = True
                elif b":" in line:
                    k, v = line[1:].decode().strip().split(":", 1)
                    if k in meta:
                        raise ValueError(f"Duplicate trailer in {name}")
                    meta[k] = v.strip()
                continue
            fields = line.split(maxsplit=22)
            if len(fields) != 23 or fields[3] != name.encode() or int(fields[5]) != size:
                raise ValueError(f"Invalid profile row in {name}")
            target = fields[0]
            if not target.startswith(b"p") or not target[1:].isdigit():
                raise ValueError(f"Invalid target ID in {name}")
            idx = int(target[1:])
            if not 0 < idx < len(lengths) or lengths[idx] != int(fields[2]) or target != f"p{idx}".encode():
                raise ValueError(f"Invalid target in {name}")
            count += 1
    expected = {"Program":"hmmsearch", "Version":"3.4 (Aug 2023)", "Pipeline mode":"SEARCH",
                "Query file":f"/embryophyta_odb10/hmms/{name}.hmm", "Target file":"/query.pep",
                "Option settings":command(name), "Current dir":"/out"}
    if not done or any(meta.get(k) != v for k,v in expected.items()) or not meta.get("Date"):
        raise ValueError(f"Missing or inconsistent completion trailer in {name}")
    return count, sha.hexdigest()


def audit(root, idx, out):
    if idx not in range(4):
        raise ValueError("Not a projection task")
    job = f"6344683_{idx}"
    task = root / "protein_qc" / job
    db = root / "qtools"
    reg = db / (REGISTER + ".tsv")
    if digest(reg) != REGISTER:
        raise ValueError("Input register changed")
    with reg.open() as f:
        row = list(csv.DictReader(f, delimiter="\t"))[idx]
    sp, n = row["species"], int(row["count"])
    pep = db / row["file"]
    if (row["idx"] != str(idx) or row["method"] != "MP" or sp != ("Cro","Pse","Vpi","Zjp")[idx]
            or row["file"] != f"panel/{sp}/MP.pep" or digest(pep) != row["hash"]):
        raise ValueError("Wrong projection input")
    with pep.open("rb") as f:
        lengths = array("I", [0])
        for k,(header, sequence) in enumerate(zip(f, f, strict=True), 1):
            if header.strip() != f">p{k}".encode() or not sequence.strip():
                raise ValueError("Noncanonical protein records")
            lengths.append(len(sequence.strip()))
    if len(lengths) != n+1:
        raise ValueError("Input count mismatch")
    log, = task.glob("busco_*.log")
    run = log.read_text()
    marker = "[hmmsearch]\t1614 of 1614 task(s) completed"
    stdout = (root / "logs" / f"quality_{job}.out").read_text()
    if (f"START {sp} MP {n}" not in stdout.splitlines() or f"{pep}: OK" not in stdout.splitlines()
            or marker not in run or marker not in (task/"busco.stdout").read_text()):
        raise ValueError("Incomplete execution record")
    search = task / SEARCH
    checkpoint = search / ".checkpoint"
    item = json.loads(checkpoint.read_text())
    entry = item.get("hmmsearch:1", {})
    if (list(item) != ["hmmsearch:1"] or entry.get("version") != "3.4"
            or entry.get("completed") != PROFILES or entry.get("args") != {} or not entry.get("time")):
        raise ValueError("Incomplete search checkpoint")
    profiles = sorted((db / "embryophyta_odb10/hmms").glob("*.hmm"))
    folder = search / "initial_run_results"
    actual = {f.name for f in folder.iterdir() if f.is_file() and not f.is_symlink()}
    if len(profiles) != PROFILES or actual != {p.stem+".out" for p in profiles}:
        raise ValueError("Different profile inventory")
    logged = [l.split("cmd call: ")[1].strip() for l in run.splitlines() if "cmd call: hmmsearch " in l]
    if sorted(logged) != sorted(command(p.stem) for p in profiles):
        raise ValueError("Different search command inventory")
    rows = []
    for profile in profiles:
        with profile.open() as f:
            names = [next(f).split() for _ in range(3)]
        name = profile.stem
        if names[1] != ["NAME",name] or names[2][0] != "LENG" or not re.fullmatch(r"\d+at3193",name):
            raise ValueError("Unexpected HMM header")
        result = folder / (name+".out")
        count, sha = verify(result, name, int(names[2][1]), lengths)
        rows.append((sp, job, name, count, result.stat().st_size, digest(profile), sha))
    with (out/"profiles.tsv").open("x") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow("species job profile rows bytes profile_sha256 result_sha256".split())
        writer.writerows(rows)
    with (out/"search.sha256").open("x") as f:
        f.write(f"{digest(checkpoint)}  .checkpoint\n")
        for row in rows:
            f.write(f"{row[-1]}  initial_run_results/{row[2]}.out\n")
    print("AUDIT_INPUT", sp, n, row[1], len(rows), sum(r[3] for r in rows), sum(r[4] for r in rows))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
