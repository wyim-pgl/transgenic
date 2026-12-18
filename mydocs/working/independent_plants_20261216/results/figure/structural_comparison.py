"""Species values and matched contrasts. Recreate with the lab Nature style."""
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


overview = {r["arm"]: r for r in read("overview")}
effects = {(r["arm"],r["baseline"]):r for r in read("macro")}
assert len(overview) == 25 and len(effects) == 38
ns.apply()
fig,(a,b) = plt.subplots(1, 2, figsize=ns.size("double", 89))
fig.subplots_adjust(left=.181,right=.98,top=.888,bottom=.257,wspace=.30)
arms = ["TG_DN","HEL","TIB","ANN","TG_PROT","GAL","TG_EV","BR3"]
labels = ["TransGenic (DNA)", "Helixer", "Tiberius", "ANNEVO", "TransGenic (protein)",
          "GALBA", "TransGenic (RNA + protein)", "BRAKER3"]
y = np.array([0,1,2,3,4.65,5.65,7.3,8.3])
values = np.array([[float(overview[t][s+"_tx_f1"]) for s in species] for t in arms])
mean = np.array([float(overview[t]["mean_tx_f1"]) for t in arms])
assert np.allclose(values.mean(axis=1),mean)
a.hlines(y+.13,values.min(axis=1),values.max(axis=1),color="#BBBBBB",linewidth=.55)
sns.scatterplot(x=values.ravel(),y=np.repeat(y+.13,4),s=8,marker="o",color="white",
                edgecolor=ns.NEUTRAL,linewidth=.5,ax=a,label="Species",zorder=2)
sns.scatterplot(x=mean,y=y-.15,s=17,marker="D",color=ns.NPG["navy"],edgecolor="white",
                linewidth=.5,ax=a,label="Four-species mean",zorder=3)
a.set_yticks(y,labels)
a.set(xlim=(.05,.56),ylim=(8.93,-.63),xlabel="Transcript F1",ylabel=None)
a.set_xticks(np.arange(.1,.6,.1))
a.set_title("Gene prediction",loc="left",pad=8)
ns.panel_letter(a,"A",x=-.45,y=1.06)
a.legend(loc="upper center",bbox_to_anchor=(.47,-.23),ncol=2,borderaxespad=0,
         columnspacing=1.2,handletextpad=.35)

donors = {"HEL":"Helixer","TIB":"Tiberius","ANN":"ANNEVO","GAL":"GALBA","BR3":"BRAKER3"}
b.axvline(0,color="#888888",linewidth=.55,dashes=(2,2))
for prefix,label,offset,marker,color in [
        ("A1","Boundaries",-.22,"o",ns.NEUTRAL),
        ("B_lr_ont","Channels",0,"^",ns.NPG["brown"]),
        ("Hybrid","Combined",.22,"s",ns.NPG["navy"])]:
    rows = [effects[prefix+"_"+t,t] for t in donors]
    d,lo,hi = np.array([[100*float(r[k]) for r in rows] for k in ("delta","low","high")])
    assert np.all((lo<=d)&(d<=hi))
    pos = np.arange(5)+offset
    b.hlines(pos,lo,hi,color=color,linewidth=1.1,zorder=1)
    b.vlines([*lo,*hi],np.tile(pos,2)-.055,np.tile(pos,2)+.055,color=color,linewidth=.65)
    sns.scatterplot(x=d,y=pos,marker=marker,color=color,s=7,linewidth=.3,edgecolor=color,
                    label=label,ax=b,zorder=3)
b.set_yticks(np.arange(5),list(donors.values()))
b.set(xlim=(-10.7,10.7),ylim=(4.53,-.53),xlabel="Change from input F1 (percentage points)",ylabel=None)
b.set_xticks([-10,-5,0,5,10],["−10","−5","0","+5","+10"])
b.set_title("Refinement by input tool",loc="left",pad=8)
ns.panel_letter(b,"B",x=-.197,y=1.06)
b.legend(loc="upper center",bbox_to_anchor=(.49,-.23),ncol=3,borderaxespad=0,
         columnspacing=1.0,handletextpad=.32)
save(fig,"structural_comparison")
