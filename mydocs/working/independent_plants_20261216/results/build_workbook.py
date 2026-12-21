"""Build an internal review workbook with the lab's three-line writer."""
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from openpyxl import load_workbook
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

root = Path(__file__).resolve().parent
wiki = Path(os.environ.get("PGL_WIKI", "/mnt/f/scratch/develop/pgl-wiki"))
writer = wiki / "paper-format/xlsx_three_line.py"
inputs = [root / f"{k}.tsv" for k in ("overview", "macro", "paired", "refinement", "structural", "diagnostics")]
inputs += [root.parent / "repeat/evidence" / f"{k}.tsv" for k in
           ("scores_by_repeat", "paired_by_repeat", "dna_overlap", "repeat_detail", "filter_means", "filters", "gap", "strata",
            "refinement_overlap", "protein_support", "busco_sources", "candidate_retention", "candidate_registry")]
inputs += [root / "protein" / f"{k}.tsv" for k in
           ("protein_means", "proteomes", "below_index_k", "coverage", "verified_jobs", "hmmer_receipts", "projection_comparison")]
inputs += [root / "zoysia" / f"{k}.tsv" for k in ("busco_check", "te_matches", "source_check")]
inputs += [root.parent / "repeat/evidence/leaf/leaf_counts.tsv"]
inputs += [root.parent / "execution" / f"{k}.tsv" for k in ("verified_counts", "delta/gpu_time")]

header = Alignment(horizontal="center", vertical="center", wrap_text=False)
body = Alignment(horizontal="left", vertical="top", wrap_text=False)
target = root / "plant_benchmark.xlsx"


def build(inputs, target, filters=("candidate_registry",)):
    with TemporaryDirectory(dir=target.parent) as work:
        tmp = Path(work) / target.name
        subprocess.run([sys.executable, writer, *inputs, tmp, "--multi"], check=True)
        wb = load_workbook(tmp)
        assert wb.sheetnames == [p.stem for p in inputs]
        for ws in wb:
            widths = [0] * ws.max_column
            for row in ws:
                for c in row:
                    c.alignment = header if c.row == 1 else body
                    s = str(c.value)
                    if c.row > 1 and ws.cell(1,c.column).value not in {"slurm_id","job","protein_id","seqid","strand","complete_busco"}:
                        if re.fullmatch(r"-?\d{1,14}", s):
                            c.value = int(s)
                            c.number_format = "#,##0"
                        elif re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", s, re.I) and ("." in s or "e" in s.lower()):
                            c.value = float(s)
                            c.number_format = "0.0000E+00" if ws.cell(1,c.column).value == "min_evalue" else "0.000000"
                            s = f"{c.value:.6f}"
                    widths[c.column-1] = max(widths[c.column-1], len(s))
            for j, width in enumerate(widths, 1):
                ws.column_dimensions[get_column_letter(j)].width = max(13, width * 1.15 + 4)
            if ws.title in filters:
                ws.auto_filter.ref = ws.dimensions
            ws.freeze_panes = "C2"
            ws.sheet_view.showGridLines = False
        wb.save(tmp)
        assert all(wb[name].auto_filter.ref == wb[name].dimensions for name in filters)
        checked = load_workbook(tmp, read_only=True)
        n = 0
        for src in inputs:
            sheet = checked[src.stem]
            with src.open() as f:
                for row, raw in zip(sheet, csv.reader(f,delimiter="\t"), strict=True):
                    for c, text in zip(row, raw, strict=True):
                        assert not c.alignment.wrap_text and c.font.name == "Arial" and c.data_type != "f"
                        assert (math.isclose(c.value,float(text),rel_tol=1e-13) if c.data_type == "n" else c.value == text)
                        assert bool(c.border.top and c.border.top.style) == (c.row == 1)
                        assert bool(c.border.bottom and c.border.bottom.style) == (c.row in (1,sheet.max_row))
                        n += 1
        checked.close()
        tmp.replace(target)
        print("Checked workbook",len(inputs),"sheets,",n,"cells")


if __name__=="__main__":
    build(inputs, target)
