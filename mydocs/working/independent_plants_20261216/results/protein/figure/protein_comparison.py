"""Completeness and taxonomic consistency in the two DNA predictions and their refinement."""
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


data = {(r["species"],r["arm"]):r for r in read("helixer")}
assert len(data) == 12
for row in data.values():
    assert int(row["complete"]) == int(row["single"]) + int(row["duplicated"])
    assert int(row["omark_below_k"]) == 0 and row["omark_assessed"] == row["n_proteins"]
    assert abs(float(row["busco_complete"]) - int(row["complete"])/1614) < 1e-10
    assert abs(float(row["omark_consistency"]) - int(row["consistent"])/int(row["omark_assessed"])) < 1e-10

ns.apply()
fig, axes = plt.subplots(1, 2, figsize=ns.size("double", 70))
fig.subplots_adjust(left=.126, right=.982, top=.84, bottom=.29, wspace=.205)
methods = [
    ("HEL", "Helixer", "o", ns.NEUTRAL, -.15),
    ("Hybrid_HEL", "Refined Helixer", "^", ns.NPG["brown"], 0),
    ("TG_DN", "TransGenic (DNA)", "s", ns.NPG["navy"], .15)]
for col,(metric,title,xlab) in enumerate([
        ("busco_complete","BUSCO completeness","Complete groups (%)"),
        ("omark_consistency","OMArk consistency","Taxonomically consistent proteins (%)")]):
    ax = axes[col]
    for key,label,marker,color,shift in methods:
        points = [100*float(data[sp,key][metric]) for sp in species]
        sns.scatterplot(x=points,y=np.arange(4)+shift,s=23,color=color,marker=marker,
                        linewidth=.35,edgecolor="white",ax=ax,label=label)
    ax.set_xlim(70,100)
    ax.set_xticks(np.arange(70,101,5))
    ax.set_ylim(3.55,-.55)
    ax.set_title(title,loc="left",pad=9)
    ax.set_xlabel(xlab)
    if col == 0:
        ax.set_yticks(np.arange(4),list(species.values()),fontstyle="italic")
    else:
        ax.set_yticks([])
    ax.get_legend().remove()
    ns.panel_letter(ax, "AB"[col], x=-.237 if col==0 else -.097, y=1.08)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.55,.01),borderaxespad=0,ncol=3,
           handletextpad=.35,columnspacing=1.6)
save(fig,"protein_comparison")
