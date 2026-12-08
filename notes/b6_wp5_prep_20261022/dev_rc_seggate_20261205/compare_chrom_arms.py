#!/usr/bin/env python3
"""Compare multiple whole-chromosome GFF3 predictions under identical unseen test-block & empty/intergenic metrics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _dag_cache_utils as CU  # noqa: E402
import eval_step2_dag_oof as EO  # noqa: E402
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4  # noqa: E402


def parse_arm_specs(arm_specs: List[str]) -> List[Tuple[str, Path]]:
    """Parse `name=path` CLI arguments in display order."""
    out: List[Tuple[str, Path]] = []
    for raw in arm_specs:
        if "=" not in raw:
            raise ValueError(f"Invalid --arm {raw!r}; expected NAME=GFF3_PATH")
        name, path_s = raw.split("=", 1)
        name = name.strip()
        path = Path(path_s.strip())
        if not name:
            raise ValueError(f"Empty arm name in {raw!r}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing GFF3 for arm {name!r}: {path}")
        out.append((name, path))
    if not out:
        raise ValueError("At least one --arm NAME=PATH is required")
    return out


def _fmt_metric(v) -> str:
    return f"{v:.4f}" if v is not None else "N/A"


def format_chrom_comparison_md(
    chrom: str,
    clen: int,
    test_spans: List[Tuple[int, int]],
    arms_out: Dict[str, dict],
) -> str:
    """Format a Markdown comparison across whole-chromosome, unseen test blocks, ORF/fusion, and empty/intergenic FP."""
    first = next(iter(arms_out.values()))
    n_ref_g = first["orf_and_fusions"]["n_ref_genes"]
    span_mb = sum(b - a for a, b in test_spans) / 1e6
    test_hdr = f"Unseen `{span_mb:.2f}-Mb` `tx / ic / bp` (`exact`)" if test_spans else "Test `N/A`"
    lines = [
        f"# Whole-Chromosome Comparison on `A. thaliana {chrom}` (`{clen:,}` bp)",
        "",
        f"| Arm | Pred Tx | `cds_bp_f1` | `bf1` | `iv_f1` | **`tx_f1`** | **`ic_f1`** | Base `Sn/Sp` | Exact Ref (`{n_ref_g:,}`) | `Int *` | Fused (`Ref`) | Empty FP Tiles (`bp`) | Intergenic `bp` | {test_hdr} |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|",
    ]
    for name, res in arms_out.items():
        sc = res["scores"]
        oa = res["orf_and_fusions"]
        ef = res["empty_and_intergenic_fp"]
        bs = res.get("gffcompare", {}).get("levels", {}).get("base", {})
        ts = res.get("test_block_scores")
        ts_oa = res.get("test_block_orf_fusions") or {}
        ts_str = (
            f"`{_fmt_metric(ts.get('cds_tx_exact'))} / {_fmt_metric(ts.get('intron_chain_exact'))} / {_fmt_metric(ts.get('cds_bp_f1'))}` (`{ts_oa.get('exact_ref_genes', 0)}/{ts_oa.get('n_ref_genes', 0)}`)"
            if ts
            else "—"
        )
        lines.append(
            f"| `{name}` | `{oa['n_tx']:,}` | `{_fmt_metric(sc.get('cds_bp_f1'))}` | `{_fmt_metric(sc.get('boundary_f1'))}` | `{_fmt_metric(sc.get('interval_f1'))}` | "
            f"**`{_fmt_metric(sc.get('cds_tx_exact'))}`** | **`{_fmt_metric(sc.get('intron_chain_exact'))}`** | "
            f"`{bs.get('sn', 0):.1f} / {bs.get('sp', 0):.1f}` | **`{oa['exact_ref_genes']:,}`** | "
            f"`{oa['n_int_stop_tx']:,}` | `{oa['n_fused_tx']}` (`{oa['n_fused_ref_genes']}`) | "
            f"`{ef['n_empty_ref_tiles_fp']}/{ef['n_empty_ref_tiles']}` (`{ef['empty_tile_fp_bp']:,}`) | "
            f"`{ef['pred_bp_outside_ref_gene_span']:,}` | {ts_str} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--ref-gff3", required=True)
    ap.add_argument("--test-blocks", default="")
    ap.add_argument("--tile-len", type=int, default=61440)
    ap.add_argument("--stride", type=int, default=30720)
    ap.add_argument("--arm", action="append", required=True, help="NAME=GFF3_PATH")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_list = parse_arm_specs(args.arm)
    seq = S4.read_fasta(Path(args.fasta), chroms=[args.chrom])[args.chrom]
    clen = len(seq)
    tiles = S4.plan_tiles({args.chrom: clen}, tile_len=args.tile_len, stride=args.stride)
    ref_cds = S4.filter_and_normalize_ref_gff3(
        Path(args.ref_gff3), out_dir / "ref.cds_only.gff3", chroms=[args.chrom], cds_only=True
    )
    test_spans = EO.parse_test_blocks(args.test_blocks, args.chrom)
    ref_test_cds = out_dir / "ref_test_blocks.cds_only.gff3"
    n_test_mrna = EO.subset_gff3_by_spans(ref_cds, ref_test_cds, args.chrom, test_spans) if test_spans else 0
    gffcmp_bin = S4.find_gffcompare()

    arms_out: Dict[str, dict] = {}
    for name, gff_p in arm_list:
        arms_out[name] = EO.audit_external_chrom_gff3(
            seq=seq,
            ref_cds=ref_cds,
            pred_gff3=gff_p,
            chrom=args.chrom,
            tiles=tiles,
            test_spans=test_spans,
            ref_test_cds=ref_test_cds if test_spans else None,
            work_dir=out_dir / f"arm_{name}",
            gffcompare_bin=gffcmp_bin,
        )

    summary = {
        "chrom": args.chrom,
        "clen": clen,
        "test_spans": [list(s) for s in test_spans],
        "n_test_ref_mrna": n_test_mrna,
        "arms": arms_out,
    }
    md = format_chrom_comparison_md(args.chrom, clen, test_spans, arms_out)
    stem = args.chrom.lower()
    (out_dir / f"{stem}_comparison.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out_dir / f"{stem}_comparison.md").write_text(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
