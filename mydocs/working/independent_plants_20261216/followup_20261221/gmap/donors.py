"""Pair version-matched donor genes with their released CDS, never a target GFF."""
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
from pathlib import Path
import re
import sys

from Bio.Seq import reverse_complement, translate
from Bio.SeqIO.FastaIO import SimpleFastaParser


def text(path):
    return gzip.open(path,"rt") if path.suffix==".gz" else path.open()


def fasta(path, frames=None, excluded=None):
    with text(path) as fh:
        seqs = {}
        for title, seq in SimpleFastaParser(fh):
            name = title.split()[0]
            if frames is not None:
                if "[pseudo=true]" in title:
                    if excluded is not None:
                        excluded["pseudo_cds"] += 1
                    continue
                found = re.search(r"\[protein_id=([^\]]+)\]",title)
                if not found:
                    raise ValueError(f"No protein ID for {name}")
                name = found[1]
                frame = re.search(r"\[frame=([123])\]",title)
                frames[name] = int(frame[1])-1 if frame else 0
            if not seq or name in seqs:
                raise ValueError(f"Missing sequence or duplicate ID {name}")
            seqs[name] = seq.upper()
    if not seqs:
        raise ValueError(f"Empty FASTA {path}")
    return seqs


def from_gff(paths, kazusa):
    genome = fasta(paths["genome"])
    frames = {}
    excluded = Counter()
    cds = fasta(paths["cds"],None if kazusa else frames,excluded)
    ignored = set()
    genes, tx, organelle, blocks = {}, {}, set(), defaultdict(list)
    with text(paths["gff"]) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            ch,_,kind,left,right,_,sign,phase,values = line.rstrip("\r\n").split("\t")
            if kind not in ("region","gene","pseudogene","mRNA","transcript","exon" if kazusa else "CDS"):
                continue
            attrs = dict(v.split("=",1) for v in values.split(";") if "=" in v)
            a,b = int(left),int(right)
            if kind=="region" and (attrs.get("genome") in ("chloroplast","mitochondrion","plastid")
                                   or attrs.get("Name") in ("MT","Pltd")):
                organelle.add(ch)
            if kind=="pseudogene" or (kind=="gene" and attrs.get("pseudo")=="true"):
                excluded["pseudo_gene_rows"] += 1
                continue
            if kind=="CDS" and ch in organelle and "protein_id" in attrs:
                ignored.add(attrs["protein_id"])
            if kind=="region" or ch in organelle or attrs.get("pseudo")=="true":
                continue
            if not 1<=a<=b<=len(genome[ch]) or sign not in ("+","-"):
                raise ValueError(f"Invalid donor coordinates {ch}:{a}-{b} {sign}")
            if kind=="gene":
                name = attrs["ID"]
                if name in genes or name in tx:
                    raise ValueError(f"Duplicate gene {name}")
                genes[name] = (ch,a,b,sign)
            elif kind in ("mRNA","transcript"):
                name=attrs["ID"]
                if name in genes or name in tx:
                    raise ValueError(f"Duplicate or colliding transcript {name}")
                tx[name] = (attrs["Parent"], ch, a, b, sign)
            else:
                parent = attrs["Parent"]
                prot = parent if kazusa else attrs["protein_id"]
                blocks[prot].append((ch,a,b,sign,parent,phase))
    if set(cds) != (set(blocks) | ignored) or (set(blocks) & ignored):
        raise ValueError(f"Donor CDS inventory mismatch: {len(set(cds)^set(blocks)^ignored)}")
    choices = defaultdict(list)
    accounting = Counter()
    for prot,coords in blocks.items():
        coords.sort()
        ch,_,_,sign,parent,_ = coords[0]
        gene = tx[parent][0] if parent in tx else parent
        if gene not in genes or (kazusa and gene!=prot):
            raise ValueError(f"Unmatched gene ID {gene} for {prot}")
        group = genes[gene]
        if parent in tx:
            _,contig,start,end,strand=tx[parent]
            if ((contig,strand)!=(ch,sign) or not group[1]<=start<=end<=group[2]
                    or not all(start<=a<=b<=end for _,a,b,_,_,_ in coords)):
                raise ValueError(f"Inconsistent transcript {parent}")
        if any((c,s,t)!=(ch,sign,parent) or c!=group[0] or s!=group[3] or
               not group[1]<=a<=b<=group[2] for c,a,b,s,t,_ in coords):
            raise ValueError(f"Inconsistent donor parent {prot}")
        seq = "".join(genome[ch][a-1:b] for _,a,b,_,_,_ in coords)
        if sign=="-":
            seq = reverse_complement(seq)
        # NCBI omits leading partial codon bases from the published CDS FASTA.
        phase = 0 if kazusa else int(coords[0 if sign=="+" else -1][-1])
        if phase != frames.get(prot,0):
            raise ValueError(f"FASTA frame vs first GFF phase mismatch: {prot}")
        if phase and seq[phase:]==cds[prot]:
            accounting["first_phase_trimmed"]+=1
        elif seq==cds[prot] and phase==0:
            accounting["identical"]+=1
        elif kazusa and cds[prot] in seq:
            accounting["inside_exons"]+=1
        else:
            raise ValueError(f"CDS mismatch {gene} {prot} {len(seq)} vs {len(cds[prot])}")
        choices[gene].append(prot)
    if not choices or (kazusa and set(choices)!=set(cds)):
        raise ValueError("Missing gene-to-CDS mapping")
    excluded["organelle_cds"] = len(ignored)
    excluded["nuclear_genes_without_cds"] = len(genes)-len(choices)
    return genes, cds, choices, accounting, excluded


def from_pgdd(paths):
    cds = fasta(paths["cds"])
    pep = fasta(paths["pep"])
    genes = {}
    with text(paths["bed"]) as fh:
        for row in csv.reader(fh,delimiter="\t"):
            ch,gene,a,b,sign = row
            if gene in genes or gene not in cds or int(a)<1 or int(b)-int(a)+1<len(cds[gene]) or sign not in ("+","-"):
                raise ValueError(f"Bad PGDD coordinate or ID {gene}")
            genes[gene]=(ch,int(a),int(b),sign)
    if not genes or genes.keys()!=cds.keys() or genes.keys()!=pep.keys():
        raise ValueError("Different PGDD identifiers")
    for name,seq in cds.items():
        if len(seq)%3 or translate(seq).removesuffix("*") != pep[name].removesuffix("*"):
            raise ValueError(f"Protein mismatch {name}")
    return genes, cds, {g:[g] for g in genes}, Counter(peptide=len(genes)), Counter()


def prepare(donor, paths, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    genes, cds, variants, qc, exclusions = from_pgdd(paths) if donor=="Ces" else from_gff(paths,donor=="ZmaW")
    out.mkdir()
    with (out/"reference.cds.fasta").open("x") as fa, (out/"reference.gff3").open("x") as gf, (out/"crosswalk.tsv").open("x") as links:
        gf.write("##gff-version 3\n")
        w=csv.writer(links,delimiter="\t",lineterminator="\n")
        w.writerow(("query","gene","source_cds","length","alternatives","sha256"))
        for i,(gene,alternatives) in enumerate(sorted(variants.items()),1):
            pid=min(alternatives,key=lambda p:(-len(cds[p]),p))
            ident=f"D{i:06d}"
            ch,a,b,sign=genes[gene]
            fa.write(f">{ident}\n{cds[pid]}\n")
            gf.write(f"{ch}\tdonor\tgene\t{a}\t{b}\t.\t{sign}\t.\tID={ident};Name={ident}\n")
            w.writerow((ident,gene,pid,len(cds[pid]),len(alternatives),hashlib.sha256(cds[pid].encode()).hexdigest()))
    counts=dict(donor=donor,release_nonpseudo_cds=len(cds),nuclear_cds=sum(map(len,variants.values())),
                queries=len(variants),identical=qc["identical"],inside_exons=qc["inside_exons"],peptide=qc["peptide"],
                first_phase_trimmed=qc["first_phase_trimmed"],
                other_isoforms=sum(len(v)-1 for v in variants.values()),
                **{k:exclusions[k] for k in ("organelle_cds","pseudo_cds","pseudo_gene_rows","nuclear_genes_without_cds")})
    if sum(qc.values())!=counts["nuclear_cds"]:
        raise ValueError("Incomplete sequence check")
    return counts


if __name__=="__main__":
    root, donor, dest=sys.argv[1:]
    raw=Path(root)
    with (raw/"sources.tsv").open() as f:
        paths={r["item"]:raw/"raw"/donor/r["filename"] for r in csv.DictReader(f,delimiter="\t") if r["donor"]==donor}
    counts=prepare(donor,paths,Path(dest))
    with (Path(dest)/"counts.tsv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=counts.keys(),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerow(counts)
    print("DONOR_VERIFIED",counts)
