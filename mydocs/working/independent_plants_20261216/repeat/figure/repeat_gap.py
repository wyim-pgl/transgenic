"""Two descriptive comparisons of the frozen DNA calls. Requires the lab nature_style module."""
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(os.environ.get("PGL_WIKI", "/mnt/f/scratch/develop/pgl-wiki"))
                       / "paper-format/nature-figures"))
import nature_style as ns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

root = Path(__file__).resolve().parent
with (root / "input/composition.tsv").open() as f:
    raw = list(csv.DictReader(f, delimiter="\t"))
data = {(r["arm"], r["species"], r["stratum"]):r for r in raw}
species = {"Vpi":"V. piasezkii", "Pse":"P. sepium", "Zjp":"Z. japonica", "Cro":"C. rotundus"}
models = ("HEL", "TG_DN")
assert len(raw) == len(data) == 80


def counts(arm, sp, group):
    r = data[arm, sp, group]
    return int(r["zero"]), int(r["lt25"])+int(r["25_to_lt50"]), int(r["ge50"])


def change(group):
    return [sum(counts("HEL", sp, shape+"_"+group)[i]-counts("TG_DN", sp, shape+"_"+group)[i]
                for sp in species for shape in ("single","multi")) for i in range(3)]


def pct(arm, sp):
    r = data[arm, sp, "all"]
    return 100*int(r["ge50"])/int(r["unique"])


short, long = change("short"), change("long")
net = [x+y for x,y in zip(short,long)]
assert net == [11045, 5631, 5290] and sum(short) == 16841 and min(short+long) >= 0
for arm in models:
    for sp in species:
        row = data[arm, sp, "all"]
        assert sum(counts(arm, sp, "all")) == int(row["unique"]) == int(row["ids"])

ns.apply()
fig, (a,b) = plt.subplots(1, 2, figsize=ns.size("double", 66), gridspec_kw={"width_ratios":[1.05,1]})
fig.subplots_adjust(left=.132, right=.98, bottom=.21, top=.71, wspace=.49)
labels = ["0%", ">0 to <50%", "≥50%"]
c_short, c_long = ns.NPG["cyan"], ns.NPG["brown"]
for values,color in ((net,c_long), (short,c_short)):
    sns.barplot(x=values, y=labels, orient="y", order=labels, errorbar=None,
                color=color, width=.60, saturation=1, ax=a)
a.set(xlim=(0,12000), xlabel="Transcript count difference (Helixer − TransGenic)",
      ylabel="CDS overlapping repeats")
a.set_xticks([0,3000,6000,9000,12000], ["0","3,000","6,000","9,000","12,000"])
a.legend(handles=[Patch(facecolor=c_short,label="CDS <1 kb"),Patch(facecolor=c_long,label="CDS ≥1 kb")],
         loc="lower left", bbox_to_anchor=(0,1.05), borderaxespad=0, ncol=2)
a.set_title("Difference by repeat fraction and CDS length", loc="left", y=1.27)
ns.panel_letter(a,"A",x=-.305,y=1.32)

h, t = [[pct(m, sp) for sp in species] for m in models]
y = list(range(len(species)))
b.hlines(y,t,h,color="#888888",linewidth=.65)
sns.scatterplot(x=h, y=y, s=35, marker="o", color="white", edgecolor=ns.NEUTRAL,
                linewidth=.9, label="Helixer", ax=b, zorder=3, clip_on=False)
sns.scatterplot(x=t, y=y, s=11, marker="s", color=ns.NPG["navy"], edgecolor="none",
                label="TransGenic", ax=b, zorder=4, clip_on=False)
b.set_yticks(y, list(species.values()), fontstyle="italic")
b.set(xlim=(0,32), ylim=(3.55,-.55), xlabel="Transcripts with ≥50% of CDS in repeats (%)")
b.set_xticks(range(0,31,5))
b.legend(loc="lower left",bbox_to_anchor=(0,1.05),borderaxespad=0,ncol=2,handletextpad=.3)
b.set_title("Frequency within each prediction set", loc="left", y=1.27)
ns.panel_letter(b,"B",x=-.243,y=1.32)
ns.save(fig,root,"repeat_gap")
svg = root / "repeat_gap.svg"
svg.write_text("".join(line.rstrip()+"\n" for line in svg.read_text().splitlines()))
