"""Fetch a public ENA file in bounded ranges, then check the file against ENA."""
import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path

from read_ids import load_manifest

WIDTH=32*1024**2


def valid(headers,data,start,end,size):
    status=re.findall(rb"^HTTP/\S+ (\d{3})",headers,re.M)
    extent=re.findall(rb"^content-range:\s*bytes ([0-9-]+/\d+)\s*$",headers,re.M|re.I)
    return (status[-1:]==[b"206"] and extent==[f"{start}-{end}/{size}".encode()]
            and len(data)==end-start+1 and b"<Error><Code>" not in data)


def fetch(row):
    size=int(row["bytes"])
    name=row["accession"]
    final=Path(name+".fastq.gz")
    if final.exists():
        raise FileExistsError(final)
    temp=final.with_suffix(".part")
    header=final.with_suffix(".header")
    md5=hashlib.md5()
    with temp.open("xb") as out:
        for start in range(0,size,WIDTH):
            end=min(start+WIDTH,size)-1
            for attempt in range(18):
                r=subprocess.run(["curl","-fsS","--connect-timeout","25","--max-time","480",
                    "--range",f"{start}-{end}","--max-filesize",str(end-start+1),
                    "--dump-header",str(header),row["url"]],stdout=subprocess.PIPE)
                head=header.read_bytes() if header.exists() else b""
                if r.returncode==0 and valid(head,r.stdout,start,end,size):
                    break
                status=re.findall(rb"^HTTP/\S+ (\d{3})",head,re.M)
                if status and status[-1].startswith(b"4") and status[-1] not in (b"408",b"429"):
                    raise RuntimeError(f"HTTP {status[-1].decode()} at {start}")
                print("DISCARDED",name,start,attempt+1,r.returncode,status[-1:],flush=True)
                time.sleep(min(30*(attempt+1),120))
            else:
                raise RuntimeError(f"No valid range for {name} at {start}")
            if not start and hashlib.sha256(r.stdout[:262144]).hexdigest()!=row["prefix_sha256"]:
                raise ValueError("Incorrect initial block")
            out.write(r.stdout)
            md5.update(r.stdout)
            print("RECEIVED",name,end+1,size,flush=True)
    if temp.stat().st_size!=size or md5.hexdigest()!=row["md5"]:
        raise ValueError("Unverified ENA file")
    temp.rename(final)
    final.chmod(0o400)
    print("ENA_CHECKED",name,size,md5.hexdigest(),flush=True)


if __name__=="__main__":
    fetch(load_manifest(sys.argv[2],sys.argv[1]))
