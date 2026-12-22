"""Rebuild the internal follow-up workbook. The original workbook is a separate output."""
from pathlib import Path
import sys

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/"results"))
from build_workbook import build


if __name__=="__main__":
    inputs=[folder/"gmap/results"/(k+".tsv") for k in
            ("four_species","target_comparison","correct_overlap","transfer","structural","paired","macro","diagnostics",
             "peptides","proteomes","below_index_k","verified_jobs","leaf")]
    inputs.extend(folder/"gmap"/k for k in ("donors.tsv","runs.tsv","file_manifest.tsv"))
    if sys.argv[1:]==["--gmap"]:
        build(inputs,folder/"gmap"/"gmap_benchmark.xlsx",("target_comparison","paired","below_index_k","file_manifest"))
        sys.exit(0)
    if len(sys.argv)>1:
        raise SystemExit("Usage: assemble_followup.py [--gmap]")
    inputs.extend(folder/"results"/(k+".tsv") for k in
                  ("evidence_totals","observations","rna_coverage","domain_counts","rna_filter_means","rna_filter_species",
                   "review_46","candidates","exact_candidate_sources"))
    inputs.extend(folder/k for k in ("evidence/alignment_receipts.tsv","evidence/leaf_all.tsv",
                  "omark/native_jobs.tsv","omark/native_comparison.tsv","omark/class_counts.tsv","omark/assignment_order.tsv",
                  "provenance/ordered_reads.tsv",
                  "slurm.tsv"))
    build(inputs,folder/"followup.xlsx",("target_comparison","paired","below_index_k","file_manifest","observations","candidates","review_46","slurm"))
