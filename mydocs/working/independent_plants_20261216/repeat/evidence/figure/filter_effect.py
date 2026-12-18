"""Prediction count differences and the cost of two virtual filters."""
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(os.environ.get("PGL_WIKI", "/mnt/f/scratch/develop/pgl-wiki"))
                       / "paper-format/nature-figures"))
import nature_style as ns
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

root = Path(__file__).resolve().parent
species = {"Vpi":"V. piasezkii", "Pse":"P. sepium", "Zjp":"Z. japonica", "Cro":"C. rotundus"}


def read(name):
    with (root / "input" / (name + ".tsv")).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(fig, name):
    ns.save(fig, root, name)
    svg = root / (name + ".svg")
    svg.write_text("".join(line.rstrip()+"\n" for line in svg.read_text().splitlines()))

from matplotlib.patches import Patch

gap = {(r["species"], r["component"]):int(r["delta"]) for r in read("gap") if r["cut"] == "ge50"}
filters = {(r["species"], r["filter"]):r for r in read("filters") if r["arm"] == "HEL" and r["cut"] == "ge50"}
total, exact, unmatched, outside = (np.array([gap[sp, k] for sp in species]) for k in
    ["repeat_total", "repeat_tp", "repeat_fp", "repeat_outside_no_evidence"])
assert len(filters) == 8 and np.array_equal(total, exact + unmatched)
assert (unmatched >= outside).all() and (outside >= 0).all()
assert (total.sum(), exact.sum(), outside.sum()) == (5290, 443, 1562)

ns.apply()
fig, (a, b) = plt.subplots(1, 2, figsize=ns.size("double", 76))
fig.subplots_adjust(left=.125, right=.978, bottom=.32, top=.86, wspace=.22)
xpos = np.arange(len(species))
fill = [ns.NPG["green"], "#D6D6D6", ns.NPG["brown"]]
for values, color in zip((total, total - outside, exact), fill[::-1]):
    sns.barplot(y=list(species), x=values, order=list(species), orient="y", errorbar=None,
                saturation=1, color=color, width=.54, ax=a)
a.set(xlim=(0, 1900), ylabel=None, xlabel="CDS structure count difference (Helixer − TransGenic)")
a.set_xticks([0, 500, 1000, 1500], ["0", "500", "1,000", "1,500"])
a.set_yticks(xpos, list(species.values()), fontstyle="italic")
a.set_title("Prediction difference in repeats", loc="left", pad=8)
a.legend(handles=[Patch(facecolor=c, label=lab) for c, lab in
          zip(fill, ("Exact match", "Other nonmatch", "Outside, no evidence"))],
          ncol=3, frameon=False, handlelength=1.35, columnspacing=1.2, handletextpad=.55,
          loc="upper center", bbox_to_anchor=(.48,-.33), borderaxespad=0)
ns.panel_letter(a, "A", x=-.239, y=1.07)

b.axvline(0, color="#949494", linewidth=.55, dashes=(2,2), zorder=0)
for key, label, ofs, marker, color in [
    ("repeat", "Repeat fraction alone", -.13, "o", ns.NEUTRAL),
    ("repeat_without_evidence", "Also require no evidence", .13, "s", ns.NPG["navy"])]:
    delta, lo, hi = np.array([[float(filters[s, key][k])*100 for s in species]
                              for k in ("delta_f1","low","high")])
    assert np.all((lo<=delta) & (delta<=hi))
    y = xpos + ofs
    b.hlines(y,lo,hi,color=color,linewidth=1.05)
    sns.scatterplot(x=delta, y=y, s=17, marker=marker, color=color, linewidth=.4,
                    edgecolor="white", label=label, ax=b, zorder=3)
b.set(yticks=[], ylabel=None, xlabel="Change in transcript F1 (percentage points)",
      xlim=(-6.5,2.45), ylim=(3.5,-.5))
b.set_xticks([-6,-4,-2,0,2], ["−6","−4","−2","0","+2"])
b.set_title("Filtering Helixer predictions", loc="left", pad=8)
b.legend(loc="upper center", bbox_to_anchor=(.48,-.33), ncol=2, borderaxespad=0,
         columnspacing=1.15, handletextpad=.35, frameon=False)
ns.panel_letter(b, "B", x=-.106, y=1.07)
save(fig, "filter_effect")
