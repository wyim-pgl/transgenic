"""Direct comparison of the original OMArk reports with four locked MP runs."""
import csv
import hashlib
from pathlib import Path
import sys

UMP = tuple(a+"_"+b for a in ("Consistent","Inconsistent","Contamination")
            for b in ("Full","Partial","Fragment")) + ("Unknown",)
OMQ = ("Single","Lost","Duplicated","Underspecific","Overspecific_S","Overspecific_D")
PANEL = [("Cro",2605224,11234),("Pse",2492402,11199),("Vpi",2601104,10386),("Zjp",2703968,17715)]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def classify(path, classes, count, protein=False):
    protein_codes = bytearray(count) if protein else None
    hogs = {}
    group, seen = None, set()
    with path.open() as f:
        for line in f:
            token = line.rstrip("\n")
            if token.startswith(">"):
                group = token[1:]
                if group not in classes or group in seen:
                    raise ValueError(f"Unknown or duplicate header: {token}")
                seen.add(group)
                code = classes.index(group)+1
            elif not group:
                raise ValueError("Missing group")
            elif protein:
                if not token.startswith("p") or not token[1:].isdigit():
                    raise ValueError("Invalid protein name")
                i = int(token[1:])-1
                if not 0 <= i < count or token != f"p{i+1}" or protein_codes[i]:
                    raise ValueError(f"Duplicate or out of range: {token}")
                protein_codes[i] = code
            else:
                if not token.startswith("HOG:") or token in hogs:
                    raise ValueError(f"Duplicate or invalid group: {token}")
                hogs[token] = group
    if seen != set(classes) or (0 in protein_codes if protein else len(hogs)!=count):
        raise ValueError(f"Incomplete classifications in {path}")
    if protein:
        return bytes(protein_codes)
    return "".join(f"{k}\t{v}\n" for k,v in sorted(hogs.items())).encode()


def compare(root, fasta, i):
    sp, n, groups = PANEL[i]
    name = "6344789_"+str(i)
    old, run = root/"protein_qc"/name, root/("native_"+sp)
    src, result = old/"omark", run/"omark"
    if digest(fasta)!="8d27d239c5710c2c52533f31565b20c5a52188aae7ae4052dc96e5fbd1fa17c6":
        raise ValueError("Wrong FASTA manifest")
    hashes = root/"logs/omark_verified_20261221.sha256"
    if digest(hashes)!="d49359789c1cf32ced3c46f40f218a1159e6a09877f2f284562022f953d088e6":
        raise ValueError("Wrong source manifest")
    for item in hashes.read_text().splitlines():
        sha,path = item.split()
        if name in path and digest(root/path) != sha:
            raise ValueError(f"Input changed: {path}")
    log = (run/"omark.log").read_text().splitlines()
    if "INFO: Done" not in log or "Exit status: 0" not in (run/"time.log").read_text():
        raise ValueError("Original OMArk has not completed")
    rows = []
    for filename in ("query.sum","query.tax","query_detailed_summary.txt","query.ump","query.omq"):
        a, b = src/filename, result/filename
        prot = filename=="query.ump"
        if prot or filename=="query.omq":
            cnt = n if prot else groups
            x,y = [classify(p, UMP if prot else OMQ, cnt, prot) for p in (a,b)]
            if x!=y:
                raise ValueError(f"Different final assignments {sp} {filename}")
            norm = hashlib.sha256(x).hexdigest()
        else:
            cnt, norm = "NA", "NA"
            if not a.stat().st_size or a.read_bytes()!=b.read_bytes():
                raise ValueError(f"Different report {sp} {filename}")
        rows.append((sp, name, filename, cnt, digest(a), digest(b), norm))
    with fasta.open() as stream:
        files = [r for r in csv.DictReader(stream, delimiter="\t") if r["job"]==name]
    if len(files)!=4 or {p.name for p in result.glob("*.fasta")}!={r["file"] for r in files}:
        raise ValueError(f"Different FASTA inventory {sp}")
    for r in files:
        file = result/r["file"]
        if file.stat().st_size!=int(r["bytes"]) or digest(file)!=r["sha256"]:
            raise ValueError(f"FASTA bytes changed {file}")
        rows.append((sp,name,file.name,r["records"],r["sha256"],r["sha256"],"NA"))
    return rows


if __name__=="__main__":
    root, fasta, out = map(Path,sys.argv[1:])
    rows = []
    for i,(sp,n,groups) in enumerate(PANEL):
        rows.extend(compare(root,fasta,i))
        print("CONFIRMED",sp,n,groups,flush=True)
    with out.open("x") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(("species","accepted_job","file","records","indexed_sha256","native_sha256","assignment_sha256"))
        w.writerows(rows)
    print("ALL_MATCH", len(rows),digest(out))
