"""Reproduce frozen Ep4 and score K=5 on the same tiles as the published diagnostic."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import cache_ep4_chrom as cache
import dag_rank as rank
import run_ep4_detection as det
from cache_ep4_chrom import CU, S4, oof

BASE_TILES = {
    "Chr4": "15bef960980723da0e79326f0b7dc62a321ba87233c609154866c93a7361dabb",
    "Chr5": "a7dec6dd06558e74f5a776f4174f2e498066deed7d8dbedeb8e8e631227ff8d1",
}
REF = {
    "Chr4": "bbeb5f8033b85c41e9a60f54a84ff8c1c143f33df251aafd31d99f80e138de69",
    "Chr5": "fc4c58994a8a1258ce3fc94276e1a853a1d522e6fe5e04b5a2dc304e791ef2ba",
}


def check_baseline(index, tile, record, original):
    if ((record["tile_idx"], record["ws"], record["we"]) != (index, tile["start0"], tile["end0"])
            or original != record["dag_de_novo"]["gsf_v2s"]):
        raise ValueError(f"Ep4 replay differs from archived tile {index}")


def replay(index, tile, dna, folder, digest, k5):
    seg, bnd = cache.read_tile(folder / f"{index:04d}.npz", tile, digest)
    pool = rank.propose(dna, seg, bnd, det.CFG, k5.top_k)
    base = rank.render_baseline(pool, det.CFG)[0]
    gsf, feats = det.dag.render_genes([c.gene for c in k5.pick(pool)], det.CFG)
    return base, gsf, feats


def run(args):
    chrom = args.chrom
    manifest = cache.read_manifest(args.cache, chrom)
    k5 = rank.load_ranker(args.frozen, det.CFG, manifest, det.FROZEN)
    seq, tiles = cache.chromosome(args.fasta, chrom)
    root = args.base / (chrom.lower()+"_oof_rc")
    old = root / "tiles_dag_de_novo.jsonl"
    ref = root / "ref.cds_only.gff3"
    if CU.file_sha256(old) != BASE_TILES[chrom] or CU.file_sha256(ref) != REF[chrom]:
        raise ValueError("Wrong baseline or annotation")
    records = [json.loads(line) for line in old.read_text().splitlines()]
    if len(records) != len(tiles):
        raise ValueError("Incomplete baseline")
    args.out.mkdir(parents=True, exist_ok=False)
    grammar = CU.load_gsf_grammar(str(args.repo))
    rows = []
    with ProcessPoolExecutor(4) as workers:
        sequences = (seq[t["start0"]:t["end0"]] for t in tiles)
        batch = workers.map(replay, range(len(tiles)), tiles, sequences, repeat(args.cache / chrom),
                            manifest["files"], repeat(k5), chunksize=2)
        for i, (tile, record, (base, gsf, feats)) in enumerate(zip(tiles, records, batch, strict=True)):
            check_baseline(i, tile, record, base)
            a, b = tile["start0"], tile["end0"]
            status = oof.classify_dag_gsf_status(gsf, b-a, grammar)
            if status == "invalid":
                raise ValueError(f"Invalid K=5 prediction at {i}")
            rows.append(dict(tile_idx=i, ws=a, we=b,
                             dag_de_novo=dict(status=status, gsf_v2s=gsf, gene_feats=feats)))
            if len(rows) % 100 == 0 or len(rows) == len(tiles):
                print(chrom, len(rows), "/", len(tiles), "Ep4 verified", flush=True)
    path = args.out / "tiles_dag_de_novo.jsonl"
    CU.write_text_atomic(path, "".join(json.dumps(r)+"\n" for r in rows))
    out = args.out / "dag_de_novo"
    scores, _ = oof.EC.filter_and_reconcile_arm(
        rows, tiles, chrom, len(seq), "dag_de_novo", det.CFG.min_p_cds_same,
        1000, ref, None, S4.find_gffcompare(), out, "transgenic_dag_de_novo")
    pred = out / "pred.cds_only.gff3"
    if chrom == "Chr4" and CU.file_sha256(pred) != "f64f9fedac1e006ffbfb852b9451a11f649db1865594a8362d24256bc0885a7e":
        raise ValueError("Chr4 K=5 GFF differs from the frozen comparison")
    report = dict(chrom=chrom, baseline_tiles_verified=len(rows), k5_sha256=det.FROZEN,
                  tiles_sha256=CU.file_sha256(path), scores=scores,
                  manifest_sha256=CU.file_sha256(args.cache / chrom / "manifest.json"),
                  orf=oof.audit_gff_orf_fusions_and_exact(seq, ref, pred, chrom))
    CU.write_json_atomic(args.out / "verified.json", report)
    print("EP4_REPLAY_DONE", chrom, scores["scores"], report["orf"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "base", "repo", "fasta", "frozen", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--chrom", choices=cache.SIZES, required=True)
    run(parser.parse_args())
