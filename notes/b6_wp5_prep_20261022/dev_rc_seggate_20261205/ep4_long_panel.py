"""Select disjoint Step 3 training windows and cache frozen K5 and corrected logits."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import eval_boundary_heads as e
from eval_boundary_heads import bi, CU, rank

TRAINED = "28060d19679338f1e533037ede9a8cb5498e849900730bd162ca893d03f9fa84"
HEAD = "e1_full"


def order(key):
    return hashlib.sha256(f"20261216:{key}".encode()).digest()


def select(rows, ids, excluded, counts=(600,120)):
    occupied = defaultdict(list)
    used = set()

    def occupy(r):
        used.add(r["rn"])
        occupied[r["species"],r["chromosome"]].append((r["start"],r["fin"]))

    for row in excluded:
        occupy(row)
    groups = defaultdict(lambda: defaultdict(list))
    for rn, sp, chrom, a, b, empty, ns in rows:
        if (rn not in ids or ns*20 > b-a or (sp=="Athaliana" and chrom in ("Chr4","Chr5"))):
            continue
        groups[b-a,empty][sp].append(dict(rn=rn,species=sp,chromosome=chrom,start=a,fin=b,empty=empty))

    result = []
    for bp in sorted(bi.SIZES,reverse=True):
        for empty, target in zip((False,True),counts,strict=True):
            group = groups[bp,empty]
            for pool in group.values():
                pool.sort(key=lambda r:order(r["rn"]),reverse=True)
            n = 0
            while n < target:
                before = n
                # Vary species order each round so every third window doesn't always select the same species.
                for sp in sorted(group,key=lambda s:order(f"{bp}:{empty}:{before}:{s}")):
                    while group[sp]:
                        row = group[sp].pop()
                        if row["rn"] not in used and not bi.rank_panel._overlaps(row,occupied):
                            occupy(row)
                            n += 1
                            result.append(dict(row,reserve=n%3==0))
                            break
                    if n == target:
                        break
                if before == n:
                    raise ValueError(f"Only {n}/{target} eligible windows for {bp}, empty={empty}")
    return result


def prepare(a2, boundary, previous):
    import duckdb
    db = boundary/"input/corpus.db"
    indices = previous/"input/step3_t1_clean_indices.json"
    prior = previous/"input/train.jsonl"
    for f,sha in ((indices,bi.rank_panel.INDEX_SHA),(prior,rank.PANEL_SHA),(db,bi.CORPUS_SHA)):
        if CU.file_sha256(f) != sha:
            raise ValueError(f"Unregistered training input {f}")
    ids = set(json.loads(indices.read_text())["train_rns"])
    blocked = [json.loads(line) for line in prior.read_text().splitlines()]
    blocked.extend(r for name in bi.PANELS for r in bi.panel(a2,name))
    with duckdb.connect(str(db),read_only=True,config={"threads":2,"memory_limit":"3GB"}) as conn:
        population = conn.execute("""
            SELECT rn,species_id,chromosome,start,fin,gff='<empty>',
                   length(sequence)-length(replace(upper(sequence),'N',''))
            FROM geneList WHERE split='train' AND NOT is_rc AND gff!=''
        """).fetchall()
        rows = select(population,ids,blocked)
        bi.rank_panel.check_disjoint(rows,blocked)
        data = conn.execute("""
            SELECT rn,sequence,gff FROM geneList WHERE split='train' AND NOT is_rc
            AND rn IN (SELECT unnest(?))
        """,[[r["rn"] for r in rows]]).fetchall()
    by_id = {i:(dna,gff) for i,dna,gff in data}
    if len(rows) != len(by_id) or len(rows) != len(data):
        raise ValueError("Missing or duplicate calibration row")
    for r in rows:
        dna,gff = by_id[r["rn"]]
        if (len(dna)!=r["fin"]-r["start"] or dna.upper().count("N")*20>len(dna)
                or not gff or (gff=="<empty>")!=r["empty"]):
            raise ValueError(f"Unexpected input at {r['rn']}")
        r.update(sequence=dna,gff=gff)
    return rows


def encode(a2, boundary, previous, out):
    import torch
    torch.set_float32_matmul_precision("highest")
    out.mkdir(parents=True,exist_ok=False)
    rows = prepare(a2,boundary,previous)
    CU.write_text_atomic(out/"train.jsonl","".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    print("PANEL_VERIFIED",len(rows),sum(r["reserve"] for r in rows),CU.file_sha256(out/"train.jsonl"))
    heads = e.load_heads(boundary/"trained",TRAINED,[HEAD])
    model,ctx = e.enc.load_ep4(a2)
    files = {}
    start = time.monotonic()
    for i,r in enumerate(rows,1):
        rn = r["rn"]
        pred = e.predict(model,ctx,heads,[HEAD],r["sequence"],rn)
        path = out/f"rn_{rn}.npz"
        CU.savez_atomic(path,old_seg=pred["k5"][0],old_bnd=pred["k5"][1],seg=pred[HEAD][0],bnd=pred[HEAD][1])
        files[str(rn)] = CU.file_sha256(path)
        if i%100 == 0 or i in (1,len(rows)):
            print("ENCODED",i,len(rows),round(time.monotonic()-start,1),flush=True)
    CU.write_json_atomic(out/"manifest.json",dict(encoder=rank.FROZEN_ENCODERS,training=TRAINED,head=HEAD,
        panel=CU.file_sha256(out/"train.jsonl"),corpus=bi.CORPUS_SHA,indices=bi.rank_panel.INDEX_SHA,
        prior=rank.PANEL_SHA,excluded=bi.PANELS,files=files))
    print("LONG_CACHE_DONE",len(files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("a2","boundary","previous","out"):
        p.add_argument("--"+key,required=True,type=Path)
    encode(**vars(p.parse_args()))
