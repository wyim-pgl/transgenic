"""Compare archived names and sequence order, without assuming distinct molecules."""
import csv
import gzip
import hashlib
import sys
from pathlib import Path


def summarize(stream, accession, fastq):
    h=hashlib.sha256()
    n=bp=0
    for line in stream:
        n+=1
        if fastq:
            if line!=f"@{accession}.{n} {n}/1\n".encode():
                raise ValueError(f"Non-ordinal FASTQ name at {n}")
            seq=stream.readline()
            plus,quality=stream.readline(),stream.readline()
            if plus!=b"+\n" or not quality.endswith(b"\n") or len(quality)!=len(seq):
                raise ValueError(f"Truncated or unexpected FASTQ record {n}")
        else:
            name,seq=line.split(b"\t")
            if name!=str(n).encode():
                raise ValueError(f"Non-ordinal SRA name at {n}")
        if len(seq)<=1 or not seq.endswith(b"\n") or seq[:-1].translate(None,b"ACGTN"):
            raise ValueError(f"Invalid sequence at {n}")
        bp+=len(seq)-1
        h.update(seq)
    if not n:
        raise ValueError("Empty read file")
    return n,bp,h.hexdigest()


def load_manifest(manifest,accession):
    files=Path(manifest)
    if hashlib.sha256(files.read_bytes()).hexdigest()!="d7e419fa3107b0d3ec36de62592374437736c5b60b1943fb4cc2d1fc18a9b438":
        raise ValueError("Different file set")
    row,=[r for r in csv.DictReader(files.read_text().splitlines(),delimiter="\t") if r["accession"]==accession]
    return row


if __name__=="__main__":
    accession,source,manifest=sys.argv[1:]
    row=load_manifest(manifest,accession)
    if source=="-":
        result=summarize(sys.stdin.buffer,accession,False)
    else:
        with gzip.open(source) as f:
            result=summarize(f,accession,True)
    if result[:2]!=(int(row["records"]),int(row["bases"])):
        raise ValueError("Incomplete record set")
    print(accession,*result,sep="\t")
