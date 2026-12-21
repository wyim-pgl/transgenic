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


ns.apply()
fig,(a,b)=plt.subplots(1,2,figsize=ns.size("double",82),gridspec_kw={"width_ratios":[1,1.17]})
fig.subplots_adjust(left=.116,right=.984,bottom=.23,top=.86,wspace=.43)
rows=[r for r in read("review_support") if r["group"]=="candidate"]
names={"HEL":"Helixer","TG_DN":"TransGenic","ANN":"ANNEVO","TIB":"Tiberius"}
before,after,labels=[],[],[]
for arm,n in zip(names,[1937,556,600,2002]):
    subset=[r for r in rows if r["arm"]==arm]
    assert len(subset)==n
    x=sum(int(r["old_unique"])>0 for r in subset)
    y=sum(int(r["unique_runs"])+int(r["old_unique"])>0 for r in subset)
    assert 0<=x<=y<=n
    before.append(100*x/n)
    after.append(100*y/n)
    labels.append(names[arm]+f"  ({n:,})")
pos=np.arange(4)
a.hlines(pos,before,after,color="#BBBBBB",linewidth=.85)
sns.scatterplot(x=before,y=pos,marker="o",facecolor="white",edgecolor=ns.NEUTRAL,linewidth=.8,
                s=24,ax=a,label="Original RNA",zorder=3)
sns.scatterplot(x=after,y=pos,marker="s",color=ns.NPG["green"],edgecolor="white",linewidth=.45,
                s=25,ax=a,label="Original or additional RNA",zorder=3)
a.set(yticks=pos,yticklabels=labels,ylim=(3.6,-.55),xlim=(0,51),xticks=np.arange(0,51,10))
a.set_xlabel("Candidates with uniquely mapped RNA reads (%)")
a.legend(loc="upper center",bbox_to_anchor=(.5,-.23),ncol=2,handletextpad=.25,columnspacing=1.2)
a.set_title("Repeat-rich candidates",loc="left",pad=9,fontsize=7)
masks={r["rule"]:r for r in read("rna_filter_means") if r["arm"]=="HEL"}
points=[("unfiltered","No filter",(6,4)),("assembly_only","Assembly and protein only",(-5,3)),
        ("original_unique","Original RNA, unique",(-5,5)),("original_any","Original RNA, any",(5,-5)),
        ("both_unique","Either set, unique",(-6,4)),("both_any","Either set, any",(5,-4))]
assert set(masks)=={r for r,_,_ in points}
for rule,label,(dx,dy) in points:
    x,y=(int(masks[rule][k]) for k in ("removed_fp","removed_tp"))
    marker="o" if rule.endswith("unique") else ("s" if rule.endswith("any") else "D")
    color=ns.NEUTRAL if rule in ("unfiltered","assembly_only") else (ns.NPG["green"] if rule.startswith("both") else ns.NPG["brown"])
    sns.scatterplot(x=[x],y=[y],marker=marker,s=24,ax=b,color=color,edgecolor="white",linewidth=.4,zorder=3)
    b.annotate(label,(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=6,
               ha="left" if dx>0 else "right",va="bottom" if dy>0 else "top")
b.set(xlim=(-85,4190),xticks=np.arange(0,4001,1000),ylim=(-5,139),yticks=np.arange(0,121,30))
b.set_xlabel("Reference mismatches excluded")
b.set_ylabel("Exact CDS matches lost")
b.set_title("Hypothetical filters for Helixer",loc="left",pad=9,fontsize=7)
for ax,letter in zip((a,b),"AB"):
    ns.panel_letter(ax,letter,x=-.115,y=1.035)
save(fig,"rna_evidence")
