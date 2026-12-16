"""Cache only the frozen sequence-mode Ep4 FWD+RC logits on the two diagnostic chromosomes."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import dag_rank as rank
import eval_step2_dag_oof as oof
from eval_step2_dag_oof import CU, S4

FASTA = "63d56962ccbbdcc974950e5ccdc3e1d3d37a665f7161f658edcd3d19e9c63973"
SIZES = {"Chr4": (18585056, 604), "Chr5": (26975502, 878)}


def chromosome(fasta, chrom):
    if chrom not in SIZES or CU.file_sha256(fasta) != FASTA:
        raise ValueError("Unregistered chromosome or reference sequence")
    seq = S4.read_fasta(fasta, chroms=[chrom])[chrom]
    tiles = S4.plan_tiles({chrom: len(seq)}, tile_len=61440, stride=30720)
    if (len(seq), len(tiles)) != SIZES[chrom]:
        raise ValueError("Unexpected chromosome length or tile count")
    return seq, tiles


def read_tile(path, tile, digest):
    if CU.file_sha256(path) != digest:
        raise ValueError(f"Corrupt tile: {path}")
    with np.load(path, allow_pickle=False) as data:
        if int(data["start"]) != tile["start0"] or int(data["end"]) != tile["end0"]:
            raise ValueError(f"Tile coordinates differ: {path}")
        seg, bnd = data["seg"], data["bnd"]
    rank.validate_logits(tile["end0"] - tile["start0"], seg, bnd)
    return seg, bnd


def read_manifest(root, chrom):
    manifest = json.loads((root / chrom / "manifest.json").read_text())
    rank.check_encoders(manifest)
    if (manifest["chrom"] != chrom or manifest["fasta_sha256"] != FASTA
            or manifest["mode"] != "de_novo" or len(manifest["files"]) != SIZES[chrom][1]):
        raise ValueError("Wrong or incomplete Ep4 cache")
    return manifest


def load_ep4(a2):
    args = argparse.Namespace(
        ckpt=str(a2 / "step3_biptr_v2_ep34_20261204/best_valid.pt"),
        config=str(a2 / "src_head/configs/b6_400m_win_v3.json"),
        base_v2_ckpt=str(a2 / "step25_gate_20261202/runs_v2/step25v2_best_dev.pt"),
        e22_safetensors=str(a2 / "ckpt_e22/B6/epoch_22/model.safetensors"),
        repo_dir=str(a2 / "src_head"), v2s_dir=str(oof.V2S_DIR),
        step25_scripts_dir=str(a2 / "step25_gate_20261202/scripts"), device="cuda:0")
    blend = dict(w_rc=0.25, max_bnd_boost=0.15)
    rank.check_encoders({**CU.build_model_provenance_meta(args), **blend})
    oof._configure_offline_hf()
    return oof.ED.setup_model_and_ctx(args)


def encode(a2, fasta, out):
    model, ctx = load_ep4(a2)
    blend = dict(w_rc=0.25, max_bnd_boost=0.15)
    ts = oof.RE.load_b6_track_spec(str(a2 / "src_head"))
    out.mkdir(parents=True, exist_ok=False)
    for chrom in SIZES:
        seq, tiles = chromosome(fasta, chrom)
        start = time.monotonic()
        files = []
        for i, tile in enumerate(tiles):
            a, b = tile["start0"], tile["end0"]
            seg, bnd = oof.RE.encode_fwd_rc_logits(
                model, ctx, seq[a:b], -(i+1), None, ts, is_denovo=True,
                model_len=tile["model_len"], **blend)
            rank.validate_logits(b-a, seg, bnd)
            path = out / chrom / f"{i:04d}.npz"
            CU.savez_atomic(path, start=a, end=b, seg=seg, bnd=bnd)
            files.append(CU.file_sha256(path))
            if (i+1) % 100 == 0 or i+1 in (1, len(tiles)):
                print(f"{chrom} {i+1}/{len(tiles)} {time.monotonic()-start:.1f}s", flush=True)
        CU.write_json_atomic(out / chrom / "manifest.json", dict(
            rank.FROZEN_ENCODERS, chrom=chrom, fasta_sha256=FASTA, mode="de_novo", files=files))
    print("EP4_CHROM_CACHE_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a2", "fasta", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    options = parser.parse_args()
    encode(options.a2, options.fasta, options.out)
