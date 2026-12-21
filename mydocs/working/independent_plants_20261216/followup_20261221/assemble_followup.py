"""Rebuild the internal follow-up workbook. The original workbook is a separate output."""
from pathlib import Path
import sys

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/"results"))
from build_workbook import build


if __name__=="__main__":
    inputs=[folder/"gmap/results"/(k+".tsv") for k in
            ("four_species","target_comparison","correct_overlap","transfer","structural","paired","macro","diagnostics",
             "peptides","proteomes","verified_jobs","leaf")]
    inputs.extend(folder/"results"/(k+".tsv") for k in
                  ("evidence_totals","observations","rna_coverage","domain_counts","rna_filter_means","rna_filter_species",
                   "review_46","candidates","exact_candidate_sources"))
    inputs.extend(folder/k for k in ("evidence/alignment_receipts.tsv","evidence/leaf_all.tsv",
                  "gmap/donors.tsv","gmap/runs.tsv","omark/native_comparison.tsv","provenance/ordered_reads.tsv",
                  "slurm.tsv"))
    build(inputs,folder/"followup.xlsx",("target_comparison","paired","observations","candidates","review_46","slurm"))
