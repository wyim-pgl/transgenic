"""Tabulate the two assays only after confirming their complete ID assignments."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import sys

from compare_omark import OMQ, PANEL, UMP, classify, digest


def matched_counts(indexed,native,labels,n,protein):
    def counts(data):
        if protein:
            return Counter(labels[x-1] for x in data)
        return Counter(line.split("\t")[1] for line in data.decode().splitlines())
    x,y=[classify(path,labels,n,protein) for path in (indexed,native)]
    if x!=y:
        raise ValueError("Different identifiers or classes")
    a,b=counts(x),counts(y)
    return x,[(label,a[label],b[label]) for label in labels]


def report(root,receipt,destination):
    with receipt.open() as stream:
        records=list(csv.DictReader(stream,delimiter="\t"))
    rows=[]
    for i,(species,n,hogs) in enumerate(PANEL):
        job=f"6344789_{i}"
        for file,labels,unit,total in (("query.ump",UMP,"protein",n),("query.omq",OMQ,"HOG",hogs)):
            r,=(q for q in records if q["species"]==species and q["file"]==file)
            a=root/"protein_qc"/job/"omark"/file
            b=root/("native_"+species)/"omark"/file
            if (r["accepted_job"]!=job or int(r["records"])!=total or
                    digest(a)!=r["indexed_sha256"] or digest(b)!=r["native_sha256"]):
                raise ValueError(f"File or denominator changed for {species} {file}")
            raw,items=matched_counts(a,b,labels,total,unit=="protein")
            if hashlib.sha256(raw).hexdigest()!=r["assignment_sha256"] or sum(x[1] for x in items)!=total:
                raise ValueError(f"Different assignments for {species} {file}")
            rows.extend((species,job,unit,k,old,new) for k,old,new in items)
    with destination.open("x") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(("species","accepted_job","unit","category","indexed_count","native_count"))
        w.writerows(rows)
    print("VERIFIED_CLASSES",len(rows),digest(destination))


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
