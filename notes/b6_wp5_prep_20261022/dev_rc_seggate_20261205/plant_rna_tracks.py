"""Construct measured PacBio or separately labelled StringTie proxy tracks for the frozen dense heads."""
import argparse
import csv
import gzip
import importlib.util
from itertools import groupby
import json
from pathlib import Path
import re
import sys

import numpy as np

from independent_inputs import digest
from plant_flcdna import select


def frozen(root):
    repo = root / "src_head" if (root / "src_head").is_dir() else root
    steps = root if repo != root else root / "notes/b6_wp5_prep_20261022"
    result = []
    for path, sha in [
        (repo / "src/transgenic/evidence/b6_track_spec.py", "46b0301301c68cc657740d73c1de7bb44548496414d12580c7846d4049e10564"),
        (steps / "step4_unified_20261202/extract_c0_eval_ev.py", "0eafc500effda7e9b34f85d988edb306c7cbd8f2974fd0ca77d34545d2410ba2"),
    ]:
        if digest(path) != sha:
            raise ValueError(f"Track code changed: {path}")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        result.append(module)
    return result


def assembled(gtf, lengths):
    # A transcript structure contributes once, independent of read depth or isoform ID.
    models, exons = {}, {}
    with gtf.open() as fh:
        if not re.fullmatch(r"# stringtie [\w.]+\.bam -p 4 -o assembled\.gtf", fh.readline().strip()):
            raise ValueError("Expected the unguided StringTie invocation")
        for raw in fh:
            if raw.startswith("#"):
                continue
            ch, source, kind, a, b, _, st, _, attrs = raw.rstrip().split("\t")
            if source != "StringTie" or st not in ("+", "-", ".") or not 1 <= int(a) <= int(b) <= lengths[ch]:
                raise ValueError("Unexpected transcript record")
            key, = re.findall(r'\btranscript_id "([^"]+)"', attrs)
            item = ch, st, int(a)-1, int(b)
            if kind == "transcript" and key not in models:
                models[key] = item
                exons[key] = []
            elif kind == "exon" and key in models and item[:2] == models[key][:2]:
                exons[key].append(item[2:])
            else:
                raise ValueError(f"Duplicate or unmatched transcript: {key}")
    rows, seen = {ch: [] for ch in lengths}, set()
    for key, (ch, st, a, b) in models.items():
        blocks = sorted(exons[key])
        if not blocks or (blocks[0][0], blocks[-1][1]) != (a, b):
            raise ValueError(f"Truncated exons: {key}")
        sig = ch, st, tuple(blocks)
        if sig in seen:
            continue
        seen.add(sig)
        junctions = [(u[1], v[0]) for u, v in zip(blocks, blocks[1:])]
        if any(x >= y for x, y in junctions):
            raise ValueError("Invalid splice boundary")
        rows[ch].append(("?" if st == "." else st, key, blocks, junctions))
    if not seen:
        raise ValueError("No assembled models")
    return rows, len(models)


def intervals(path, run):
    with gzip.open(path, "rt") as fh:
        for line in fh:
            ch, st, name, blocks, introns = line.rstrip("\n").split("\t")
            if name.split(".")[0] != run:
                raise ValueError("Wrong run in interval file")
            items = [[tuple(map(int, iv.split("-"))) for iv in item.split(",") if iv]
                     for item in (blocks, introns)]
            yield ch, (st, name, *items)


def rasterize(rows, sp, src, length, ts, ex, chunk=245760):
    # Each genomic position belongs to a single chunk. Route both junction endpoints even across a seam.
    buckets = [ex.WindowBucket() for _ in range(0, length, chunk)]
    for st, name, exons, introns in rows:
        if st not in ("+", "-", "?"):
            raise ValueError("Unknown strand")
        for a, b in exons:
            if not 0 <= a < b <= length:
                raise ValueError("Exon outside assembly")
            for k in range(a//chunk, (b-1)//chunk + 1):
                buckets[k].blocks.append((src, st, name, a, b))
        for a, b in introns:
            if not 0 <= a < b <= length:
                raise ValueError("Intron outside assembly")
            for k in {a//chunk, (b-1)//chunk}:
                buckets[k].junctions.append((src, st, name, a, b))
    ans = np.empty((length, 7), dtype=np.float16)
    start = ts.source_base(src)
    for i, bucket in enumerate(buckets):
        a, b = i*chunk, min((i+1)*chunk, length)
        tracks = ex.build_window_arrays(bucket, sp, a, b, str(i), [], {src}, ts)[0]
        if not np.all(tracks[:, start+7] == 1) or np.any(tracks[:, :start]) or np.any(tracks[:, start+8:]):
            raise ValueError("Unexpected active channels")
        ans[a:b] = tracks[:, start:start+7]
        buckets[i] = None
    return ans


def build(a2, base, manifest, sp, mode, target):
    if digest(manifest / "assemblies.tsv") != "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd":
        raise ValueError("Wrong assembly register")
    ts, ex = frozen(a2)
    if sp == "Ath":
        if mode != "assembly_proxy":
            raise ValueError("This pilot tests only StringTie conversion")
        path = base / "header.sam"
        lengths = dict((k, int(v)) for k,v in re.findall(r"@SQ\tSN:([^\t]+)\tLN:(\d+)", path.read_text()))
        rna = base
        fa_sha = None
    else:
        fa = base / "prepped" / sp / "nuclear.fa"
        with (manifest / "assemblies.tsv").open() as fh:
            row, = [r for r in csv.DictReader(fh, delimiter="\t") if r["species"] == sp]
        fa_sha = digest(fa)
        if fa_sha != row["nuclear_fasta_sha256"]:
            raise ValueError("Genome mismatch")
        lengths = {r.split()[0]: int(r.split()[1]) for r in Path(str(fa)+".fai").read_text().splitlines()}
        if len(lengths) != int(row["n_seq"]) or sum(lengths.values()) != int(row["bp"]):
            raise ValueError("Invalid FASTA index")
        rna = fa.parent / "rna"
    target.mkdir(exist_ok=False, parents=True)
    hashes, sources, streams, totals = {}, {}, [], {}
    if mode == "assembly_proxy":
        src = "est"
        gtf = rna / "assembled.gtf"
        role = "assembled.sha256" if sp == "Ath" else "rna.sha256"
        checks = {k:h for h,k in (r.split() for r in (rna / role).read_text().splitlines())}
        if digest(gtf) != checks["assembled.gtf"]:
            raise ValueError("StringTie file changed")
        sources = checks
        proxy, raw_n = assembled(gtf, lengths)
        print("STRUCTURES", raw_n, sum(map(len, proxy.values())))
    else:
        src = "pacbio"
        for run in ("SRR35247226","SRR35247227","SRR35247228","SRR35247229"):
            select(sp, "lr_input", run)
            folder = base / "lr_input" / sp / run / "audit"
            qc = json.loads((folder / "qc.json").read_text())
            path = folder / "intervals.tsv.gz"
            if (qc["species"],qc["run"],qc["role"]) != (sp,run,"lr_input") or digest(path) != qc["intervals"]:
                raise ValueError("Wrong PacBio input")
            sources[run] = qc["intervals"]
            streams.append((groupby(intervals(path, run), key=lambda r:r[0]), qc["by_chrom"]))
    for ch, length in lengths.items():
        if mode == "assembly_proxy":
            rows = proxy[ch]
        else:
            rows = []
            for groups, counts in streams:
                name, group = next(groups)
                before = len(rows)
                rows.extend(item for _,item in group)
                if name != ch or len(rows)-before != counts[ch]:
                    raise ValueError("Incomplete or reordered RNA")
        tracks = rasterize(rows, sp, src, length, ts, ex)
        path = target / f"{ch}.npz"
        np.savez_compressed(path, tracks=tracks)
        with np.load(path, allow_pickle=False) as loaded:
            if not np.array_equal(loaded["tracks"], tracks) or not np.isfinite(tracks).all():
                raise ValueError("Track write failed")
        hashes[ch] = digest(path)
        totals[ch] = len(rows)
        print("TRACK", ch, length, len(rows), int(np.count_nonzero(tracks)), hashes[ch])
        del rows, tracks
    if any(next(groups, None) for groups,_ in streams):
        raise ValueError("Unregistered chromosomes")
    report = dict(species=sp, mode=mode, fasta=fa_sha, sources=sources, hashes=hashes,
                  units=totals, track_spec=ts.TRACK_SPEC_SHA, code=digest(Path(__file__)))
    (target / "tracks.json").write_text(json.dumps(report, sort_keys=True, indent=1)+"\n")
    print("RNA_TRACKS_VERIFIED", sp, mode, len(hashes), digest(target / "tracks.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("a2", "base", "manifest"):
        p.add_argument(name, type=Path)
    p.add_argument("sp", choices=("Vpi","Pse","Cro","Zjp","Ath"))
    p.add_argument("mode", choices=("pacbio","assembly_proxy"))
    p.add_argument("target", type=Path)
    build(**vars(p.parse_args()))
