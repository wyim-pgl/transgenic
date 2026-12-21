"""Validate the external RNA runs before collecting any cross-library table."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from audit_alignment import reconcile


def check_logs(dump, fastp, alignment, n):
    fastp = re.sub(r"^reads failed due to (?:adapter dimer|too short|too many N|low quality): [0-9]+$",
                   "",fastp,flags=re.M)
    if re.search(r"(?i)killed|failed|fatal|no space|traceback|error:|segmentation fault", dump+fastp+alignment):
        raise ValueError("Tool reported a failure")
    for tag, value in [("spots read",n),("reads read",2*n),("reads written",2*n)]:
        hits=re.findall(rf"^{tag}\s*:\s*([,\d]+)",dump,re.M)
        if len(hits)!=1 or int(hits[0].replace(",",""))!=value:
            raise ValueError("Incomplete SRA extraction")
    rate=re.findall(r"Overall alignment rate:\s*([\d.]+)%",alignment)
    if len(rate)!=1 or not 0<=float(rate[0])<=100 or "time used:" not in fastp:
        raise ValueError("Missing alignment or filtering summary")
    return float(rate[0])


def checked_files(folder, manifest):
    sums={}
    for line in (folder/manifest).read_text().splitlines():
        sha,name=line.split()
        if name in sums or Path(name).name!=name or not re.fullmatch("[0-9a-f]{64}",sha):
            raise ValueError(f"Invalid entry {name}")
        sums[name]=sha
    subprocess.run(["sha256sum","-c","--quiet",manifest],cwd=folder,check=True)
    return sums


def main(root, dest):
    path=root/"provenance/short_runs.tsv"
    if hashlib.sha256(path.read_bytes()).hexdigest()!="606b2b99710a41a32354b3e4c9cb3570ed077bcb7a23a10bd832d7fc7c57b27a":
        raise ValueError("RNA lock changed")
    with path.open() as f:
        all_runs=list(csv.DictReader(f,delimiter="\t"))
    records=[]
    for row in all_runs:
        run, n=row["run"],int(row["pairs"])
        d=root/"rna"/run
        a=checked_files(d,"aligned.sha256")
        b=checked_files(d,"support.sha256")
        c=checked_files(d,"screen.sha256")
        subprocess.run(["samtools","quickcheck","-v",str(d/"aligned.bam")],check=True)
        report=(d/"alignment.summary").read_text()
        rate=check_logs((d/"dump.log").read_text(), (d/"fastp.log").read_text(), (d/"hisat.log").read_text(),n)
        original,retained,mapped=map(int,(d/"counts.tsv").read_text().split())
        summary=json.loads((d/"fastp.json").read_text())["summary"]
        if original!=n or retained!=reconcile(n,summary,report,mapped) or abs(rate-50*mapped/retained)>.00501:
            raise ValueError(f"Unexpected denominators {run}")
        for table,target in (("support.tsv","targets"),("screen.tsv","flagged")):
            with (root/target/(row["species"]+".tsv")).open() as f, (d/table).open() as g:
                ids=lambda stream:[(item["arm"],item["protein_id"],item["group"]) for item in csv.DictReader(stream,delimiter="\t")]
                if ids(f)!=ids(g):
                    raise ValueError(f"Missing or unexpected evidence for {run}")
        records.append(dict(species=row["species"],run=run,sample=row["sample"],original_pairs=n,
                retained_pairs=retained,mapped_primary_reads=mapped,mapping_pct=rate,bam_sha256=a["aligned.bam"],
                bai_sha256=a["aligned.bam.bai"],review_sha256=b["support.tsv"],screen_sha256=c["screen.tsv"]))
        print("VERIFIED",run,n,retained,mapped,flush=True)
    with dest.open("x") as f:
        w=csv.DictWriter(f, fieldnames=list(records[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    print("RECONCILED",len(records),hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
