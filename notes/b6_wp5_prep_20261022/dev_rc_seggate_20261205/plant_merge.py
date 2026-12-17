"""Reconcile verified shard calls on the original chromosomes, before scoring."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import plant_ep4_dna as dna
import plant_gff as gff
import plant_refine as ref
from plant_ep4_dna import CU, S4

DIRECT = ("TG_LR", "TG_PROT", "TG_EV")


def partition_receipts(records, sp, tool):
    rows = sorted([r for r in records if (r["species"], r["tool"]) == (sp,tool)],
                  key=lambda r:int(r["task"]))
    expected = [i for i in range(sum(dna.PARTS.values())) if dna.partition(i)[0] == sp]
    if not expected or [int(r["task"]) for r in rows] != expected:
        raise ValueError("Missing, duplicate or unregistered task")
    return rows


def checked_tiles(path, ids, tiles, tool):
    if tool not in DIRECT:
        yield from ref.read_calls(path, ids, tiles, tool)
        return
    with gzip.open(path, "rt") as f:
        for i, line in zip(ids, f, strict=True):
            r = json.loads(line)
            if (r[:4] != ref.mark(i, tiles[i]) or len(r) != 5 or set(r[4]) != {tool}
                    or not isinstance(r[4][tool], str)):
                raise ValueError("Wrong coordinates or input mode")
            yield r


def load_tasks(incoming, receipts, sp, tool, tiles, genome_sha):
    input_key = None
    for r in receipts:
        task = int(r["task"])
        _, part = dna.partition(task)
        ids = dna.owned(sp, part, len(tiles))
        base = incoming / tool / r["job"]
        f, path = base / "done.json", base / "tiles.jsonl.gz"
        if CU.file_sha256(f) != r["meta"] or CU.file_sha256(path) != r["calls"]:
            raise ValueError("Transport mismatch")
        info = json.loads(f.read_text())
        expected = dict(pilot=False, task=task, count=len(ids), species=sp, tool=tool, calls=r["calls"])
        if any(info[k] != v for k,v in expected.items()) or len(ids) != int(r["windows"]):
            raise ValueError("Partial, pilot or wrong partition")
        if tool in DIRECT:
            key = info["sources"]
            sources = {"TG_PROT":{"protein"}, "TG_EV":{"protein","assembly_proxy"}, "TG_LR":{"pacbio"}}
            if (info["fasta"] != genome_sha or set(key)!=sources[tool]
                    or info["mode"] != ("de_novo" if tool=="TG_PROT" else "evidence_on")):
                raise ValueError("Channel provenance mismatch")
            if info["code"] == "1a434fa7f26ee5d0d682e3e17ead27759c4668f2e55dd6525616acf51d9ec533":
                if info["share_code"] != "2d5d1093b5e1f9b40efd06755259bdfda3540b227a3fdf8b53f6446fde2465af":
                    raise ValueError("Sharing implementation mismatch")
                required = sum(i in (ids.start,ids.stop-1) or tiles[i]["is_leftmost"] or tiles[i]["is_rightmost"]
                               for i in ids)
                if info["paired"] and (tool=="TG_LR" or info["dna_replays"]!=required):
                    raise ValueError("Incomplete independent DNA replay")
            elif info["code"] != "6b9545ca4838d592d5f0c0a7346fbde1673f3e1be3e15e1f01bded11f76e9018":
                raise ValueError("Unregistered channel code")
        else:
            if info["code"] != "825c94eb44b9375826df46c6eebbef4cfeb2b473068aa3148c3fb81fd6088a0c":
                raise ValueError("Decoder changed")
            key = info["gff"]
        if not key or (input_key is not None and key != input_key):
            raise ValueError("Mixed evidence sources")
        input_key = key
        yield from checked_tiles(path, ids, tiles, tool)


def merge_calls(records, tiles, names, lengths, manifest):
    import step0_modes_and_refinement as s
    ref.check_source(manifest / "tg_code.sha256", [Path(mod.__file__) for mod in (s,s.SD,s.EO,s.RE,S4)])
    by_arm = {name: [] for name in names}
    local_id = -1
    for i, t in enumerate(tiles):
        local_id = 0 if t["is_leftmost"] else local_id+1
        row = next(records)
        if row[:4] != ref.mark(i, t) or row[4].keys() != by_arm.keys():
            raise ValueError("Changed tile plan or arms")
        _, ch, ws, we, calls = row
        for name, gsf in calls.items():
            if not gsf:
                continue
            if s.EO.classify_dag_gsf_status(gsf, we-ws, ref.grammar()) != "non-empty-valid":
                raise ValueError("Corrupt GSF")
            genes = S4.extract_tile_gene_candidates(
                gsf,ch,ws,we,lengths[ch],s.rb,is_leftmost=t["is_leftmost"],
                is_rightmost=t["is_rightmost"],edge_margin=1000,source_tile=local_id)
            if len(genes) != sum(bool(block) for block in gsf.split("<gene>")):
                raise ValueError("Lost a decoded gene")
            by_arm[name].extend(genes)
    if next(records, None) is not None:
        raise ValueError("Extra tile")
    return by_arm


def merge(manifest, fasta, incoming, out, sp, tool):
    if CU.file_sha256(manifest / "locked.sha256") != dna.LOCK:
        raise ValueError("Manifest changed")
    with (manifest / "assemblies.tsv").open() as f:
        row, = [r for r in csv.DictReader(f, delimiter="\t") if r["species"] == sp]
    seqs, tiles = dna.windows(fasta,row)
    lengths = {k:len(v) for k,v in seqs.items()}
    del seqs
    if len(tiles) != dna.COUNTS[sp]:
        raise ValueError("Incomplete tile plan")
    with (incoming / "checked_tasks.tsv").open() as f:
        receipts = partition_receipts(csv.DictReader(f,delimiter="\t"),sp,tool)
    names = [tool] if tool in DIRECT else ref.arms(tool)
    with (manifest / "runs.tsv").open() as f:
        registered = {r["arm"] for r in csv.DictReader(f,delimiter="\t") if r["species"]==sp}
    if not set(names) <= registered:
        raise ValueError("Unregistered predictions")
    records = load_tasks(incoming, receipts, sp, tool, tiles, row["nuclear_fasta_sha256"])
    by_arm = merge_calls(records, tiles, names, lengths, manifest)
    out.mkdir(exist_ok=False,parents=True)
    results = {}
    for name in names:
        raw = by_arm.pop(name)
        kept = S4.reconcile_whole_genome_candidates(raw, prune_edge_fragments=True)
        path = out / name / "pred.gff3"
        n = S4.write_candidates_gff3(kept, path, source="TransGenic_"+name, cds_only=True)
        with path.open() as fh:
            checked = gff.verify(fh, lengths)
        if checked["genes"] != n or n != len(kept):
            raise ValueError("Output GFF lost genes")
        results[name] = dict(**checked, sha256=CU.file_sha256(path), before_merge=len(raw))
        print("RECONCILED",sp,name,results[name])
        del kept,raw
    report = dict(species=sp, tool=tool, fasta=row["nuclear_fasta_sha256"], tiles=len(tiles),
                  receipts=receipts, results=results, code=CU.file_sha256(Path(__file__)))
    if tool in DIRECT:
        # All partitions were checked for the same evidence in load_tasks.
        first = incoming / tool / receipts[0]["job"] / "done.json"
        if CU.file_sha256(first) != receipts[0]["meta"]:
            raise ValueError("Changed source receipt")
        report["sources"] = json.loads(first.read_text())["sources"]
    CU.write_json_atomic(out/"verified.json",report)
    print("MERGE_VERIFIED",sp,tool,len(tiles),CU.file_sha256(out/"verified.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("manifest","fasta","incoming","out"):
        p.add_argument(key,type=Path)
    p.add_argument("sp", choices=dna.PARTS)
    p.add_argument("tool", choices=ref.TOOLS+DIRECT)
    merge(**vars(p.parse_args()))
