"""Link already-scored proteins back to CDS structures, without changing predictions."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from refinement_overlap import METHODS, SOURCES, frozen, inputs, subsets, rs

DNA = (*SOURCES, "TG_DN")
ARMS = (*DNA, *(method+"_"+src for src in SOURCES for method in METHODS))
PROFILE = "result/run_embryophyta_odb10/full_table.tsv"
CLASSES = ("Consistent", "Inconsistent", "Contamination")
PARTS = ("Full", "Partial", "Fragment")


def read_ump(file, ids, skipped):
    labels = {i: "below_k" for i in skipped}
    valid = {"Unknown", *(a+"_"+b for a in CLASSES for b in PARTS)}
    group = None
    for line in file.read_text().splitlines():
        if line.startswith(">") and line[1:] in valid:
            group = line[1:]
            valid.remove(group)
        elif group and line in ids and line not in labels:
            labels[line] = group
        else:
            raise ValueError(f"Invalid or repeated OMArk entry: {line}")
    if labels.keys() != ids:
        raise ValueError("Incomplete OMArk partition")
    return labels


def read_busco(file, ids, counts):
    status, hits = {}, defaultdict(set)
    for line in file.read_text().splitlines():
        if line.startswith("#"):
            continue
        group, tag, *fields = line.split("\t")
        if status.setdefault(group, tag) != tag or (tag != "Missing" and fields[0] not in ids):
            raise ValueError(f"Unexpected BUSCO assignment in {group}")
        if tag in ("Complete", "Duplicated"):
            hits[group].add(fields[0])
    for name, field in zip(("Complete", "Duplicated", "Fragmented", "Missing"),
                           ("single", "duplicated", "fragments", "missing")):
        assert Counter(status.values())[name] == int(counts[field])
    assert len(status) == 1614 and len(hits) == int(counts["complete"])
    return set(status), hits


def origins(hits, bands, outside, unique):
    totals = Counter()
    for ids in hits.values():
        span = [bands[i] for i in ids]
        bucket = ("all_zero" if max(span)==0 else "some_repeat_below50" if max(span)<3
                  else "all_ge50" if min(span)>=3 else "mixed_ge50")
        totals[bucket] += 1
    return dict(complete_groups=len(hits), all_zero=totals["all_zero"],
                some_repeat_below50=totals["some_repeat_below50"], mixed_ge50=totals["mixed_ge50"],
                all_ge50=totals["all_ge50"], all_outside_unobserved_ge50=sum(v <= outside for v in hits.values()),
                all_unique_outside_unobserved_ge50="NA" if unique is None else sum(v <= unique for v in hits.values()))


def tally(ids, labels, present):
    detail = Counter(labels[i] for i in ids)
    counts = {a.lower(): sum(detail[a+"_"+b] for b in PARTS) for a in CLASSES}
    return dict(proteins=len(ids), assessed=len(ids)-detail["below_k"], below_k=detail["below_k"],
                **counts, unknown=detail["Unknown"], consistent_full=detail["Consistent_Full"],
                consistent_partial=detail["Consistent_Partial"], consistent_fragment=detail["Consistent_Fragment"],
                complete_hit_proteins=len(ids & present))


def index_proteins(path, genome, job, codons, tmp):
    genes, phases, _ = rs.sc.read_models(path, genome)
    if len(genes) != len(phases) or rs.sc.longest(genes) != set(phases):
        raise ValueError("Non-bijective gene-to-protein map")
    checked = rs.panel.proteome(genes, phases, genome, tmp, codons)
    if (checked["protein_sha256"] != job["protein_sha256"] or
        checked["representative_proteins"] != len(phases) or len(phases) != int(job["proteins"])):
        raise ValueError("Translation or order mismatch")
    return {k: f"p{i}" for i, k in enumerate(sorted(phases), 1)}


def species_results(row, root, paths, scores, info, codons, folder, out):
    sp = row["species"]
    genome, masks, gold, ref, rna, protein = inputs(row, root, paths)
    calls = {arm: index_proteins(paths[sp, arm], genome, info[sp, arm][0], codons, out/(arm+".pep"))
             for arm in ARMS}
    records, summary, linked, registry = [], [], [], {}
    by_arm = {}
    if sp == "Vpi":
        from leaf import leaf_reads
        rs.red.checked(Path(leaf_reads.__file__), "31985db3e7b6b3e7c9445f7ef2248e375e7a8c85ecebbc3ab9dd20c495613d96")
        leaf, index = leaf_reads.read_leaf(folder.parent/"vpi_leaf", genome)
    all_groups = None
    for arm, mapping in calls.items():
        job, stats, skipped = info[sp, arm]
        source = folder / "protein_qc" / job["job"]
        ids = set(mapping.values())
        labels = read_ump(source/"omark/query.ump", ids, skipped)
        group_ids, hits = read_busco(source/PROFILE, ids, stats)
        if all_groups is None:
            all_groups = group_ids
        assert all_groups == group_ids
        present = set().union(*hits.values())
        check = tally(ids, labels, present)
        for key in ("consistent", "inconsistent", "contamination", "unknown"):
            assert check[key] == int(stats[key])
        assert check["assessed"] == int(stats["omark_assessed"])
        sets = subsets(set(mapping), masks, gold, ref, rna, protein)
        assert (len(sets["exact"]), len(mapping), len(gold)) == scores[sp, arm]
        sets["outside"] = {k for k in mapping if rs.relationship(k, gold, ref) == rs.MATCH.index("outside")}
        sets["unobserved"] = {k for k in mapping if not rs.support(k, rna) and not rs.support(k, protein)}
        bands, short = {}, set()
        for key, i in mapping.items():
            length, _, bands[i], _ = rs.red.describe(key, masks)
            if length < 1000:
                short.add(i)
        groups = {name: {mapping[k] for k in keys} for name, keys in sets.items()}
        groups["zero"] = {i for i in ids if not bands[i]}
        groups["positive_lt50"] = {i for i in ids if 0 < bands[i] < 3}
        if arm in DNA:
            unique = set(mapping).difference(*(calls[a] for a in DNA if a != arm))
            groups["unique_of_four"] = {mapping[k] for k in unique}
            candidates = groups["unique_of_four"] & groups["outside"] & groups["unobserved"]
            for band in ("zero", "positive_lt50"):
                groups["unique_outside_unobserved_"+band] = candidates & groups[band]
            special = candidates & groups["outside_unobserved_ge50"]
            groups["unique_outside_unobserved_ge50"] = special
            for key, i in mapping.items():
                if i not in special:
                    continue
                chrom, strand, parts = key
                length, bp, _, _ = rs.red.describe(key, masks)
                busco = ",".join(sorted(g for g, members in hits.items() if i in members))
                observation, reads = "NA", None
                if sp == "Vpi":
                    observation = rs.OBS[rs.support(key, leaf)]
                    reads = leaf_reads.chain_hits(index, key)
                registry[sp, arm, i] = dict(species=sp, arm=arm, protein_id=i, seqid=chrom,
                    start1=parts[0][0]+1, end1=max(b for _, b in parts), strand=strand,
                    cds_intervals=len(parts), cds_bp=length, repeat_bp=bp, omark=labels[i],
                    complete_busco=busco or "NA", leaf_overlap=observation,
                    leaf_chain_reads="NA" if reads is None else reads, A1="NA", B_lr_ont="NA", Hybrid="NA")
        for name, subset in groups.items():
            for length, part in (("lt1kb", subset & short), ("ge1kb", subset-short)):
                records.append(dict(species=sp, arm=arm, group=name, cds_length=length,
                                    **tally(part, labels, present)))
        if arm in SOURCES:
            group = "unique_outside_unobserved_ge50"
            for method in METHODS:
                name = method+"_"+arm
                target = calls[name]
                mask = rs.mark(genome, target)
                classes = {s:set() for s in ("identical", "different_same", "opposite_only", "no_overlap")}
                for k in sets["outside_unobserved_ge50"]:
                    if mapping[k] in groups[group]:
                        overlap = rs.support(k, mask)
                        category = ("identical" if k in target else "different_same" if overlap>=2
                                    else "opposite_only" if overlap else "no_overlap")
                        classes[category].add(mapping[k])
                        registry[sp, arm, mapping[k]][method] = category
                del mask
                for category, part in classes.items():
                    linked.append(dict(species=sp, source=arm, arm=name, group=group, overlap=category,
                                       **tally(part, labels, present)))
        by_arm[arm] = hits, bands, groups["outside_unobserved_ge50"], groups.get("unique_outside_unobserved_ge50")
    for arm, (hits, *details) in by_arm.items():
        # Assign each complete orthogroup once, even if several proteins match.
        others = (["TG_DN"] if arm!="TG_DN" else list(SOURCES))
        others += ([method+"_"+arm for method in METHODS] if arm in SOURCES else
                   [arm.split("_")[-1]] if arm not in DNA else [])
        for other in ["NA", *others]:
            selected = hits if other=="NA" else {k: v for k, v in hits.items() if k not in by_arm[other][0]}
            summary.append(dict(species=sp, arm=arm, not_complete_in=other, **origins(selected, *details)))
    return records, summary, linked, registry


def main(root, work, dest):
    from plant_ep4_dna import S4
    import step4_proteome_eval as prot

    if not __debug__ or rs.digest(Path(prot.__file__)) != "48ece738f325c03258225ea9c68dd986d00dc0e3e71b166d5f5f15590059fa7d":
        raise ValueError("Use the pinned translation module without -O")
    paths, scores = frozen(root, work)
    folder = work/"repeat/proof39"
    hashes = rs.red.checked(folder/"logs/proof39.sha256",
                            "b305a58a18c2768c5b224055a94b2696bdecaf2da61b46962c7a341e58a036bc")
    for line in hashes.read_text().splitlines():
        sha, file = line.split()
        rs.red.checked(folder/file, sha)
    audit = folder/"protein_audit/6344795"
    jobs = rs.panel.read_tsv(rs.red.checked(work/"quality32/qa_proteins32.checked.tsv",
                             "460b2fbc8b65375b957e67e5685b0a2e77fbd27b2c2ad78aca9428952cb1d355"))
    stats = rs.panel.read_tsv(rs.red.checked(work/"quality32/proteomes.tsv",
                              "a1c8ad220090ede91ed559728cd625b85fad7d85cc05585a1d9ee0d9396dd505"))
    skipped = defaultdict(set)
    for item in rs.panel.read_tsv(audit/"unsearched.tsv"):
        skipped[item["species"], item["arm"]].add(item["protein_id"])
    info = {}
    for job, counts, cov in zip(jobs, stats, rs.panel.read_tsv(audit/"coverage.tsv"), strict=True):
        key = job["species"], job["arm"]
        assert all((r["species"], r["arm"]) == key for r in (counts, cov))
        if job["arm"] in ARMS:
            rs.red.checked(folder/"protein_qc"/job["job"]/PROFILE, cov["full_table_sha256"])
            assert key not in info and int(job["omark_below_k"]) == len(skipped[key])
            info[key] = job, counts, skipped[key]
    assert len(info) == 52
    dest.mkdir()
    records, summary, linked, registry = [], [], [], {}
    for row in rs.red.registers(work/"manifest", work/"repeat/inputs.tsv"):
        with TemporaryDirectory(dir=dest) as tmp:
            r, s, c, entries = species_results(row, root, paths, scores, info, prot.CODON_TABLE, folder, Path(tmp))
        records.extend(r)
        summary.extend(s)
        linked.extend(c)
        registry.update(entries)
        print("PROTEINS_VERIFIED", row["species"], len(r), len(s), flush=True)
    assert len(records) == 1064 and len(summary) == 184 and len(linked) == 144
    assert len(registry) == 5095
    for name, rows in [("protein_support", records), ("busco_sources", summary),
                       ("candidate_retention", linked), ("candidate_registry", list(registry.values()))]:
        output = dest/(name+".tsv")
        rs.panel.write(output, rows)
        print("COMPLETE", name, len(rows), rs.digest(output))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
