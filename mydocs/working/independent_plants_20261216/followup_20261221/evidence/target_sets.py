"""Extract privately held CDS intervals and measure Vitis read support on the frozen panel."""
from collections import Counter
from pathlib import Path
import sys

from leaf import leaf_reads as leaf
from refinement_overlap import SOURCES, frozen, inputs, rs


def read_summary(arm, calls, index):
    counts = Counter()
    for key in calls:
        hits = leaf.chain_hits(index,key)
        if hits is not None:
            counts[min(2,hits)] += 1
    n = sum(counts.values())
    return dict(species="Vpi", arm=arm, structures=len(calls), multi=n, zero=counts[0],
                one=counts[1], two_plus=counts[2], read_fraction=counts[2]/n if n else "NA",
                independent_molecules="NA")


def choose(calls, exact, unsupported, candidates):
    if candidates & exact or not (exact | candidates) <= calls or not unsupported <= exact:
        raise ValueError("Incompatible candidate or control group")
    groups = {k:"candidate" for k in candidates}
    groups.update({k:"exact_unobserved" if k in unsupported else "exact_observed" for k in exact})
    return groups


def main(base, work, out):
    if not __debug__:
        raise ValueError("Verification requires assertions")
    paths, scores = frozen(base, work)
    registry = rs.red.checked(work/"repeat/proof39/registry_check/candidate_registry.tsv",
            "7b40930346909b9547846dc2c6f7927532e148de48a1289ca44d50a5077915cb")
    candidates = rs.panel.read_tsv(registry)
    labels = []
    out.mkdir()
    for row in rs.red.registers(work/"manifest",work/"repeat/inputs.tsv"):
        sp = row["species"]
        genome, masks, gold, ref, rna, protein = inputs(row, base, paths)
        if sp == "Vpi":
            _, ix = leaf.read_leaf(work/"repeat/vpi_leaf", genome)
            summary = [read_summary("reference",gold,ix)]
        targets = []
        for key, path in sorted(paths.items()):
            name, arm = key
            if name != sp or (sp != "Vpi" and arm not in SOURCES+("TG_DN",)):
                continue
            models = rs.sc.read_models(path,genome)[1]
            assert (sum(k in gold for k in models), len(models), len(gold))==scores[key]
            if sp == "Vpi":
                summary.append(read_summary(arm, models, ix))
            if arm in SOURCES+("TG_DN",):
                ids = {k:f"p{i}" for i,k in enumerate(sorted(models),1)}
                expected = {r["protein_id"]:r for r in candidates if r["species"]==sp and r["arm"]==arm}
                selected = {k for k,i in ids.items() if i in expected}
                exact = {k for k in models if k in gold and rs.red.describe(k,masks)[2]>=3}
                no_evidence = {k for k in exact if not rs.support(k,rna) and not rs.support(k,protein)}
                groups = choose(set(models), exact, no_evidence, selected)
                assert len(selected) == len(expected)
                for k, tag in sorted(groups.items()):
                    ch, strand, cds = k
                    i = ids[k]
                    length, repeat, band, _ = rs.red.describe(k,masks)
                    assert band>=3
                    if tag == "candidate":
                        r = expected[i]
                        assert (ch,strand) == (r["seqid"],r["strand"])
                        assert (cds[0][0]+1,max(b for a,b in cds),length,repeat,len(cds))==tuple(
                            int(r[n]) for n in ("start1","end1","cds_bp","repeat_bp","cds_intervals"))
                        assert not rs.support(k,rna) and not rs.support(k,protein)
                        assert rs.relationship(k,gold,ref) == rs.MATCH.index("outside")
                    targets.append(dict(arm=arm,protein_id=i,group=tag,chrom=ch,strand=strand,
                                        cds=",".join(f"{a}-{b}" for a,b in cds)))
                labels.append(dict(species=sp,arm=arm,candidates=len(selected),exact=len(exact),
                                   exact_unobserved=len(no_evidence)))
            del models
        if sp=="Vpi":
            assert len(summary)==25
            rs.panel.write(out/"leaf_all.tsv",summary)
            del ix
        p = out/(sp+".tsv")
        rs.panel.write(p,targets)
        print("TARGETS",sp,len(targets),rs.digest(p),flush=True)
        del genome, masks, gold, ref, rna, protein
    assert [sum(r[k] for r in labels) for k in ("candidates","exact","exact_unobserved")]==[5095,14460,426]
    rs.panel.write(out/"target_counts.tsv",labels)
    print("ALL_TARGETS_VERIFIED")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
