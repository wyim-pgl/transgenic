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

ns.apply()
fig, ((a,b),(c,d)) = plt.subplots(2, 2, figsize=ns.size("double", 122))
fig.subplots_adjust(left=.122, bottom=.178, top=.916, right=.973, hspace=.823, wspace=.454)
bands = ("zero", "positive_lt50", "ge50")
labels = ("0%", ">0 to <50%", "≥50%")
colors = [ns.NPG[k] for k in ("green", "lavender", "brown")]
markers = ["o","s","^"]
positions = np.arange(4)
effects = {r["group"]:r for r in read("paired_by_repeat") if r["species"]=="Mean"}
assert len(effects)==4
for y, (band, color, marker) in enumerate(zip(("all",*bands), [ns.NEUTRAL,*colors], ["D",*markers])):
    point, lo, hi = [100*float(effects[band][k]) for k in ("hel_minus_tg","low","high")]
    assert lo < point < hi
    a.plot([lo, hi], [y,y], color=color, linewidth=1.2)
    sns.scatterplot(x=[point], y=[y], marker=marker, s=31, color=color, edgecolor="white",
                    linewidth=.45, ax=a, zorder=3, legend=False)
a.set_yticks(positions, ("All", *labels))
a.set(xlim=(0,5), ylim=(3.55,-.55), xticks=range(6), xlabel="Helixer − TransGenic F1 (percentage points)")
a.set_title("Transcript F1 difference by CDS repeat fraction", loc="left", pad=9)

pairs = read("busco_sources")
values = []
for method, arm, other, total in [("Helixer","HEL","TG_DN",640),("TransGenic","TG_DN","HEL",170)]:
    selected = [r for r in pairs if r["arm"]==arm and r["not_complete_in"]==other]
    n = [sum(int(r[key]) for r in selected) for key in ("all_zero","some_repeat_below50","all_ge50")]
    assert len(selected)==4 and sum(n)==total and all(int(r["mixed_ge50"])==0 for r in selected)
    values.extend((method, band, size) for band, size in zip(labels,n))
method, band, size = map(np.array, zip(*values))
sns.barplot(y=band, x=size, hue=method, hue_order=['Helixer','TransGenic'], order=labels, orient="h", saturation=1, errorbar=None, width=.65,
            palette=[ns.NEUTRAL,ns.NPG["navy"]], ax=b)
for bar in b.patches:
    if bar.get_width() < 10:
        b.text(bar.get_width()+5,bar.get_y()+bar.get_height()/2,str(int(bar.get_width())),
               va="center", ha="left", fontsize=6)
b.set(xlim=(0,465), xlabel="Complete BUSCO groups unique to one method", ylabel=None)
b.set_title("Repeat fraction of complete BUSCO hits", loc="left", pad=9)
b.legend(loc="upper right", frameon=False, bbox_to_anchor=(1.02,.67), handlelength=1.6)

data = read("protein_support")
for delta, band, lab, color, marker in zip((-.235,0,.235),bands,labels,colors,markers):
    selected = [r for r in data if r["arm"]=="HEL" and r["group"]=="unique_outside_unobserved_"+band]
    assert len(selected)==8
    rates = []
    for sp in species:
        part = [r for r in selected if r["species"]==sp]
        n, total = [sum(int(r[key]) for r in part) for key in ("unknown","assessed")]
        assert len(part)==2 and 0 <= n <= total
        rates.append(n*100/total)
    sns.scatterplot(x=rates, y=positions+delta, marker=marker, s=24, color=color, edgecolor="white",
                    linewidth=.3, ax=c, label=lab)
c.set_yticks(positions, list(species.values()), fontstyle="italic")
c.set(xlim=(0,100), ylim=(3.53,-.53), xlabel="Helixer-only candidates classified as unknown (%)")
c.legend(frameon=False, ncol=3, title="CDS repeat fraction", loc="upper center",
         bbox_to_anchor=(.49,-.36), handletextpad=.3, columnspacing=1.1, borderaxespad=0, title_fontsize=6)
c.set_title("OMArk classification by species", loc="left", pad=9)

src = [r for r in read("refinement_overlap") if r["arm"]=="Hybrid_HEL"]
order = ("All calls", "Exact matches", "Candidates ≥50%")
rows = []
for group in ("pred","exact","unique_outside_unobserved_ge50"):
    subset = [r for r in src if r["group"]==group]
    total, keep, same, opposite, none = [sum(int(r[k]) for r in subset)
        for k in ("before","identical","different_same","opposite_only","no_overlap")]
    assert len(subset)==4 and total==keep+same+opposite+none
    rows.append((keep,same+opposite,none))
amounts = np.array(rows)
assert list(amounts.sum(axis=1)) == [117663,37877,1937]
layout = 100*amounts.cumsum(axis=1)/amounts.sum(axis=1,keepdims=True)
fill = [ns.NPG["navy"],"#CFCFCF",ns.NPG["salmon"]]
for values, color in zip(layout.T[::-1],fill[::-1]):
    sns.barplot(y=list(order), x=values, order=order, orient="h", saturation=1,
                errorbar=None, width=.51, color=color, ax=d)
d.set(xlim=(0,100), xlabel="Original Helixer CDS structures (%)", ylabel=None)
d.set_title("CDS overlap after refinement", loc="left", pad=9)
d.legend(handles=[Patch(facecolor=x, label=y) for x,y in
          zip(fill, ("Identical","Other overlap","No overlap"))], frameon=False,
         loc="upper center", ncol=3, bbox_to_anchor=(.50,-.36), handlelength=1.3,
         columnspacing=1.1, handletextpad=.45, borderaxespad=0)
for ax,l in zip((a,b,c,d),"ABCD"):
    ns.panel_letter(ax,l,x=-.25, y=1.082)
save(fig,"repeat_evidence")
