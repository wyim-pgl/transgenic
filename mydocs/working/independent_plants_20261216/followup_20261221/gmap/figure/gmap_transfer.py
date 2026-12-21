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
species = {"Vpi":"Vitis piasezkii", "Pse":"Periploca sepium", "Zjp":"Zoysia japonica", "Cro":"Cyperus rotundus"}


def read(name):
    with (root / "input" / (name + ".tsv")).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(fig, name):
    ns.save(fig, root, name)
    svg = root / (name + ".svg")
    svg.write_text("".join(line.rstrip()+"\n" for line in svg.read_text().splitlines()))


def one(rows, **keys):
    item, = (r for r in rows if all(r[k]==v for k,v in keys.items()))
    return item


pairs=[("Vpi","Vvi","Vitis vinifera"),("Pse","Crosea","Catharanthus roseus"),
       ("Zjp","ZmaW","Zoysia matrella"),("Cro","Cros","Carex rostrata"),
       ("Pse","Nol","Nerium oleander"),("Cro","Ces","Cyperus esculentus")]
transfer,stats,paired=map(read,("transfer","structural","paired"))
assert (len(transfer),len(stats),len(paired))==(24,432,432)
labels,rate,cds,exons=[],[],[],[]
for i,(sp,d,name) in enumerate(pairs):
    key={"species":sp,"donor":d,"role":"main" if i<4 else "extra","n":"1"}
    t=one(transfer,**key)
    hit,total=int(t["mapped_queries"]),int(t["queries"])
    assert hit+int(t["unmapped"])==total and hit==int(t["paths"])
    rate.append(100*hit/total)
    for method,points in (("cds",cds),("mapped_exons",exons)):
        r=one(stats,**key,method=method,unit="tx")
        value=float(r["f1"])
        assert abs(2*int(r["tp"])/(int(r["pred"])+int(r["ref"]))-value)<1e-12
        points.append(value)
    labels.append(name+"  →  "+species[sp])

ns.apply()
fig,(a,b,c)=plt.subplots(1,3,figsize=ns.size("double",86),
        gridspec_kw={"width_ratios":[.84,1,1.23]})
fig.subplots_adjust(left=.259,right=.986,bottom=.245,top=.86,wspace=.36)
y=np.arange(len(pairs))
sns.barplot(y=labels,x=rate,order=labels,orient="h",saturation=1,width=.45,errorbar=None,
            color=ns.NPG["green"],ax=a)
a.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel="Mapped donor genes (%)")
for label in a.get_yticklabels():
    label.set_fontstyle("italic")
a.set_title("CDS projection",loc="left",pad=9,fontsize=7)
for x,offset,color,marker,label in [(cds,-.105,ns.NPG["green"],"o","CDS"),(exons,.105,ns.NPG["brown"],"^","Aligned exons")]:
    sns.scatterplot(x=x,y=y+offset,s=21,color=color,marker=marker,ax=b,label=label,edgecolor="white",linewidth=.35,zorder=3)
top=np.ceil((max(cds+exons)+.02)*10)/10
b.set(xlim=(-.012,top),xlabel="Exact CDS F1")
b.set_title("GMAP structures",loc="left",pad=9,fontsize=7)
c.axvline(0,color="#888888",linewidth=.5,dashes=(2,2))
for arm,offset,marker,color,label in [("HEL",-.135,"o",ns.NEUTRAL,"Helixer"),
                                     ("TG_DN",.135,"s",ns.NPG["navy"],"TransGenic (DNA)")]:
    matched=[one(paired,species=sp,donor=d,n="1",method="cds",baseline=arm) for sp,d,_ in pairs]
    diff,low,high=np.array([[100*float(r[k]) for r in matched] for k in ("delta","low","high")])
    assert np.all(low<=high)
    c.hlines(y+offset,low,high,color=color,linewidth=1.15,zorder=2)
    for ends in (low,high):
        c.vlines(ends,y+offset-.04,y+offset+.04,color=color,linewidth=.55,zorder=2)
    sns.scatterplot(x=diff,y=y+offset,marker=marker,s=5,color=color,linewidth=.3,ax=c,
                    edgecolor=color,label=label,zorder=3)
c.set(xlabel="F1 difference (percentage points)")
c.set_title("GMAP minus DNA prediction",loc="left",pad=9,fontsize=7)
for ax in (b,c):
    ax.set_yticks([])
    ax.legend(loc="upper center",bbox_to_anchor=(.48,-.23),ncol=2,columnspacing=1,handletextpad=.25)
for ax,letter in zip((a,b,c),"ABC"):
    ax.set_ylim(5.5,-.5)
    ax.axhline(3.5,color="#888888",linewidth=.45,dashes=(2,2))
    ns.panel_letter(ax,letter,x=-.128,y=1.04)
save(fig,"gmap_transfer")
