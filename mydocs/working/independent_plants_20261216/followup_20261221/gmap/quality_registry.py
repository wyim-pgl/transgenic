"""Register native GMAP CDS proteins for the same BUSCO and OMArk pipeline."""
from pathlib import Path
import sys

from plant_quality import digest, TAXA
from plant_panel import read_tsv,write
from score_gmap import SOURCES


def registry(rows,root):
    if len(rows)!=len(SOURCES) or {(r["species"],r["donor"]) for r in rows}!=SOURCES.keys():
        raise ValueError("Mismatched donor assignments")
    result=[]
    for i,row in enumerate(sorted(rows,key=lambda r:(r["species"],r["donor"]))):
        sp,d=row["species"],row["donor"]
        file=sp+"_"+d+".pep"
        path=root/file
        if (row["role"]!=SOURCES[sp,d] or row["n"]!="1" or digest(path)!=row["protein_sha256"]):
            raise ValueError(f"Unexpected case or peptide file {file}")
        with path.open() as stream:
            n=0
            for title in stream:
                n+=1
                if title.strip()!=f">p{n}" or not stream.readline().strip():
                    raise ValueError(f"Missing or duplicated FASTA records {file}")
        if n!=int(row["representative_proteins"]) or n<=0:
            raise ValueError("Protein denominator changed")
        result.append(dict(idx=i,species=sp,method="GMAP_"+d,taxid=TAXA[sp],count=n,
                           hash=row["protein_sha256"],file="gmap21/"+file))
    return result


if __name__=="__main__":
    folder=Path(sys.argv[1])
    dest=folder/"gmap_registry.tsv"
    write(dest,registry(read_tsv(folder/"peptides.tsv"),folder/"pep"))
    print("PEPTIDE_REGISTRY",digest(dest))
