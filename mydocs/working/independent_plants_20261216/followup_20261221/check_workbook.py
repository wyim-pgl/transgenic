"""Use an isolated output to test the same writer used for both workbooks."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"results"))
from build_workbook import build


def test_tables():
    with TemporaryDirectory(dir=Path(__file__).parent) as d:
        folder=Path(d)
        t=folder/"review.tsv"
        t.write_text("protein_id\tmin_evalue\tn\tjob\np1\t3.5e-80\t17\t6346085\n")
        target=folder/"test.xlsx"
        build([t],target,("review",))
        book=load_workbook(target)
        s=book["review"]
        assert s["B2"].value==3.5e-80 and "E" in s["B2"].number_format
        assert s["C2"].value==17 and s.auto_filter.ref=="A1:D2" and s.freeze_panes=="C2"
        assert s["D2"].value=="6346085"
        book.close()


if __name__=="__main__":
    test_tables()
