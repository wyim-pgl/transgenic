"""Fetch a public ENA file in bounded ranges, then check the file against ENA."""
import argparse
import hashlib
import re
import subprocess
import time
from pathlib import Path

from read_ids import load_manifest

WIDTH=32*1024**2


def valid(headers,data,start,end,size,*,ftp=False):
    if not 0<=start<=end<size or len(data)!=end-start+1 or b"<Error><Code>" in data:
        return False
    if ftp:
        lines=headers.splitlines()
        restart=[s for s in lines if s.startswith(b"350 ")]
        return (f"213 {size}".encode() in lines and any(s.startswith(b"150 ") for s in lines)
                and restart==([f"350 Restart position accepted ({start}).".encode()] if start else []))
    status=re.findall(rb"^HTTP/\S+ (\d{3})",headers,re.M)
    extent=re.findall(rb"^content-range:\s*bytes ([0-9-]+/\d+)\s*$",headers,re.M|re.I)
    return status[-1:]==[b"206"] and extent==[f"{start}-{end}/{size}".encode()]


def fetch(row,*,ftp=False):
    url=row["url"].replace("https://","ftp://",1) if ftp else row["url"]
    # FTP SIZE reports the entire file. HTTP returns the requested range length.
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
                    "--range",f"{start}-{end}",*([] if ftp else ["--max-filesize",str(end-start+1)]),
                    "--dump-header",str(header),url],stdout=subprocess.PIPE)
                head=header.read_bytes() if header.exists() else b""
                if r.returncode==0 and valid(head,r.stdout,start,end,size,ftp=ftp):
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession")
    parser.add_argument("manifest")
    parser.add_argument("--ftp",action="store_true",help="Use the ENA public FTP service")
    args=parser.parse_args()
    fetch(load_manifest(args.manifest,args.accession),ftp=args.ftp)
