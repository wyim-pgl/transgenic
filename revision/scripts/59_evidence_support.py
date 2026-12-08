#!/usr/bin/env python3
"""Frozen B1 evidence support, issue #24.

Coordinates throughout are 1-based inclusive genomic intervals, including introns
on the minus strand. Chains are stored in genomic order; strand is a separate key.
SAM fixtures are supported without third-party packages; BAMs are streamed through
samtools. A PAF alone cannot establish the SAM supplementary/chimera exclusions.
See EVIDENCE_SCORER_READINGS.md for the input contract and unresolved rule gates.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median


class EvidenceError(ValueError):
    """Missing or inconsistent evidence must not become an unsupported prediction."""


class RuleUnresolved(EvidenceError):
    """A frozen rule needs an author decision, not an implementation default."""


SOURCES = ("ONT", "PacBio", "EST", "FL-cDNA")
THRESHOLDS = {"ONT": 3, "PacBio": 2, "EST": 2, "FL-cDNA": 2}
CHAIN_READINGS = {
    "chain_support_single_read": "primary",
    "chain_support_threshold": "sensitivity",
}
CHAIN_DECISION = {"who": "author", "date": "2026-09-05",
                  "primary_declared_before_real_addition_scoring": True}
VALID_ROLES = ("b1_validation_only", "c2_training_eligible", "excluded", "sensitivity_set")
PCR_LINKAGE_MODES = ("strict_clique", "connected_component")
VALID_5P_CODES = ("5C", "5I")
VALID_3P_CODES = ("3C", "3I")
VALID_INTERNAL_CODES = ("IC", "IP", "IM", "IX")
COMPLETENESS_POPULATIONS = ("train_track", "valid_track", "eval_input", "score")
GENE_LENGTH_BINS = (
    ("lt_1kb", 0, 999),
    ("1kb_3kb", 1000, 2999),
    ("3kb_10kb", 3000, 9999),
    ("ge_10kb", 10000, None),
)
INCOMPLETE_WORK = []
CIGAR = re.compile(r"(\d+)([MIDNSHP=X])")
CS = re.compile(r"(:\d+|=[A-Za-z]+|\*[A-Za-z]{2}|[+-][A-Za-z]+|~[A-Za-z]{2}\d+[A-Za-z]{2})")


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def sam_lines(path, samtools="samtools"):
    if str(path).endswith(".bam"):
        # A failed decoder is not an empty evidence source.
        p = subprocess.Popen([samtools, "view", "-h", str(path)], stdout=subprocess.PIPE,
                             text=True)
        try:
            yield from p.stdout
        finally:
            p.stdout.close()
            rc = p.wait()
        require(rc == 0, f"samtools view failed ({rc}): {path}")
    else:
        require(not str(path).endswith((".paf", ".paf.gz")),
                "PAF alone lacks SAM flags; supply original BAM/SAM with cs and ts tags")
        with open_text(path) as f:
            yield from f


@dataclass(frozen=True)
class Alignment:
    read: str
    flag: int
    contig: str
    start: int
    mapq: int
    cigar: str
    tags: dict
    end: int
    query_length: int
    aligned_query: int
    blocks: tuple
    introns: tuple

    @property
    def read_strand(self):
        return "-" if self.flag & 16 else "+"


def parse_sam(line):
    if line.startswith("@") or not line.strip():
        return None
    f = line.rstrip("\n").split("\t")
    require(len(f) >= 11, "SAM row has fewer than 11 fields")
    flag, start, mapq = int(f[1]), int(f[3]), int(f[4])
    tags = {}
    for tag in f[11:]:
        p = tag.split(":", 2)
        require(len(p) == 3 and p[0] not in tags, f"{f[0]}: malformed/duplicate SAM tag")
        tags[p[0]] = p[2]
    if flag & 4:
        return Alignment(f[0], flag, f[2], start, mapq, f[5], tags, start, 0, 0, (), ())
    ops = CIGAR.findall(f[5])
    require(ops and "".join(n + op for n, op in ops) == f[5], f"{f[0]}: invalid CIGAR")
    pos, block_start, qlen, aligned = start, start, 0, 0
    blocks, introns = [], []
    for n, op in ops:
        n = int(n)
        require(n > 0, f"{f[0]}: zero CIGAR operation")
        if op in "MIS=XH":
            qlen += n
        if op in "MI=X":
            aligned += n
        if op == "N":
            require(pos > block_start, f"{f[0]}: empty exon")
            blocks.append((block_start, pos - 1))
            introns.append((pos, pos + n - 1))
            pos += n
            block_start = pos
        elif op in "MD=X":
            pos += n
    require(pos > block_start and qlen > 0, f"{f[0]}: empty alignment")
    blocks.append((block_start, pos - 1))
    return Alignment(f[0], flag, f[2], start, mapq, f[5], tags,
                     pos - 1, qlen, aligned, tuple(blocks), tuple(introns))


def transcript_strand(aln, uf=False, oriented_strand=None):
    ts = aln.tags.get("ts")
    require(ts in (None, "+", "-", "?"), f"{aln.read}: invalid ts tag")
    if uf:
        require(ts in (None, "+", "?"), f"{aln.read}: ts contradicts audited -uf")
        strand = aln.read_strand
    elif ts in ("+", "-"):
        # ts is relative to the original read, including in reverse SAM records (A39).
        strand = aln.read_strand if ts == "+" else ("+" if aln.read_strand == "-" else "-")
    else:
        strand = None
    require(oriented_strand in (None, "+", "-"), "invalid oriented genomic strand")
    if oriented_strand:
        require(strand in (None, oriented_strand), f"{aln.read}: conflicting strand evidence")
        strand = oriented_strand
    return strand


@dataclass(frozen=True)
class Edit:
    op: str
    length: int
    ref_start: int


def parse_cs(aln):
    value = aln.tags.get("cs")
    require(value is not None, f"{aln.read}: missing cs tag (converted PAF is not a substitute)")
    tokens = CS.findall(value)
    require(tokens and "".join(tokens) == value, f"{aln.read}: malformed cs")
    pos, qlen, edits, introns = aln.start, 0, [], []
    for token in tokens:
        op = token[0]
        n = (int(token[1:]) if op == ":" else int(token[3:-2]) if op == "~"
             else 1 if op == "*" else len(token) - 1)
        require(n > 0, f"{aln.read}: empty cs operation")
        edits.append(Edit(op, n, pos))
        if op == "~":
            introns.append((pos, pos + n - 1))
        if op != "+":
            pos += n
        if op in ":=*+":
            qlen += n
    require(pos - 1 == aln.end and tuple(introns) == aln.introns and qlen == aln.aligned_query,
            f"{aln.read}: cs/CIGAR disagreement")
    return edits


def anchor_ok(edits, index, direction, width, max_mismatch, exclusion):
    """Nearest exonic reference bases; clipping and another intron cannot supply anchors."""
    bases, mismatches = 0, 0
    j = index + direction
    while 0 <= j < len(edits):
        edit = edits[j]
        if edit.op == "~":
            break
        if edit.op in "+-":
            if bases < exclusion:
                return False
            # Beyond the exclusion zone an indel is permitted; deleted bases
            # still cannot supply aligned anchor length.
        else:
            take = min(width - bases, edit.length)
            bases += take
            if edit.op == "*":
                mismatches += take
        if bases >= width:
            return mismatches <= max_mismatch
        j += direction
    return False


def canonical(genome, contig, intron, strand):
    require(contig in genome, f"genome missing contig {contig}")
    start, end = intron
    seq = genome[contig]
    if start < 1 or end > len(seq) or end - start < 3:
        return False
    motifs = (seq[start - 1:start + 1].upper(), seq[end - 2:end].upper())
    return motifs == (("GT", "AG") if strand == "+" else ("CT", "AC"))


def correct_junction(genome, contig, raw, strand, source):
    radius = {"ONT": 3, "PacBio": 1, "EST": 0, "FL-cDNA": 0}[source]
    if radius == 0:
        return raw, "uncorrected"
    candidates = [(raw[0] + d, raw[1] + a)
                  for d in range(-radius, radius + 1) for a in range(-radius, radius + 1)
                  if canonical(genome, contig, (raw[0] + d, raw[1] + a), strand)]
    if len(candidates) > 1:
        return None, "ambiguous_correction"
    if candidates:
        return candidates[0], "canonical" if candidates[0] == raw else "corrected"
    return raw, "noncanonical"


@dataclass(frozen=True)
class Junction:
    raw: tuple
    corrected: tuple | None
    status: str
    accepted: bool
    canonical: bool


def call_junctions(aln, genome, strand, source):
    require(source in SOURCES, f"unknown source: {source}")
    edits = parse_cs(aln)
    width, mismatches, zone = (15, 1, 8) if source in ("EST", "FL-cDNA") else (20, 2, 6)
    result = []
    for i, edit in enumerate(edits):
        if edit.op != "~":
            continue
        raw = (edit.ref_start, edit.ref_start + edit.length - 1)
        if strand is None:
            result.append(Junction(raw, None, "strand_ambiguous", False, False))
            continue
        corrected, status = correct_junction(genome, aln.contig, raw, strand, source)
        anchored = all(anchor_ok(edits, i, direction, width, mismatches, zone)
                       for direction in (-1, 1))
        if not anchored:
            status = "anchor_failed"
        result.append(Junction(raw, corrected, status, anchored and corrected is not None,
                               corrected is not None and canonical(genome, aln.contig, corrected, strand)))
    return tuple(result)


def alignment_rejection(records, mapq=20, allow_equal_best=False):
    """Inspect the whole read group before accepting its primary, irrespective of record order."""
    mapped = [r for r in records if not r.flag & 4]
    if any(r.flag & 2048 or r.tags.get("SA") for r in mapped):
        return "supplementary_or_chimeric"
    primary = [r for r in mapped if not r.flag & 0x900]
    if len({(r.contig, r.read_strand) for r in primary}) > 1:
        return "cross_contig_or_strand"
    if len(primary) != 1:
        return "unmapped" if not mapped else "ambiguous_primary"
    a = primary[0]
    if a.mapq < mapq:
        return "mapq"
    if not allow_equal_best and any(r is not a and r.tags.get("AS") is not None and
                                    r.tags.get("AS") == a.tags.get("AS") for r in mapped):
        return "equal_best_placement"
    return None


def wilson(successes, total):
    require(0 <= successes <= total, "invalid binomial counts")
    if total == 0:
        return None, None, None
    z = 1.959963984540054
    p = successes / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return p, max(0., centre - radius), min(1., centre + radius)


@dataclass(frozen=True)
class Addition:
    addition_id: str
    locus_id: str
    species: str
    assembly: str
    contig: str
    strand: str
    cds_start: int
    cds_end: int
    locus_start: int
    locus_end: int
    introns: tuple
    novel_introns: tuple
    novelty: str
    filter_pass: bool
    exact_cds_match: bool
    control: str = "addition"

    def __post_init__(self):
        require(self.strand in ("+", "-"), "addition requires genomic strand")
        require(self.locus_start <= self.cds_start <= self.cds_end <= self.locus_end,
                f"{self.addition_id}: invalid locus/CDS span")
        require(tuple(sorted(set(self.introns))) == self.introns,
                f"{self.addition_id}: introns must be unique, genomic-ordered")
        require(all(self.cds_start < d <= a < self.cds_end for d, a in self.introns),
                f"{self.addition_id}: intron outside CDS")
        require(all(a < d for (_, a), (d, _) in zip(self.introns, self.introns[1:])),
                f"{self.addition_id}: overlapping introns")
        require(set(self.novel_introns) <= set(self.introns), "novel introns not in chain")
        require(self.novelty in ("junction-novel", "combination-novel", "reference-alt"),
                "invalid novelty class")
        require(bool(self.novel_introns) == (self.novelty == "junction-novel"),
                "novelty class disagrees with novel introns")
        require(type(self.filter_pass) is bool and type(self.exact_cds_match) is bool,
                "filter_pass/exact_cds_match must be frozen booleans")
        require(self.control in ("addition", "positive", "negative"), "unknown control class")


@dataclass
class Observation:
    alignment: Alignment
    species: str
    assembly: str
    source: str
    dataset: str
    run: str
    library: str
    bioproject: str
    genotype_stratum: str
    annotation_independence: str
    model_independent: bool
    strand: str | None
    junctions: tuple
    molecule: str = ""
    metadata: dict = field(default_factory=dict)
    complete_5p_code: str | None = None
    complete_3p_code: str | None = None
    read_internal_code: str | None = None
    completeness_meta: dict = field(default_factory=dict)

    @property
    def chain(self):
        # Keeping failed calls in the structure prevents deletion of a bad extra intron
        # from manufacturing an otherwise exact chain.
        return tuple(j.corrected if j.corrected is not None else j.raw for j in self.junctions)


def overlaps(obs, addition):
    a = obs.alignment
    return (obs.species == addition.species and obs.assembly == addition.assembly and
            a.contig == addition.contig and a.start <= addition.locus_end and
            a.end >= addition.locus_start)


def spanning(obs, start, end):
    return obs.alignment.start <= start and obs.alignment.end >= end


def callable_dimensions(addition, observations):
    same = [o for o in observations if overlaps(o, addition) and o.strand == addition.strand]
    chain = bool(addition.introns) and any(spanning(o, addition.introns[0][0] - 20,
                                                 addition.introns[-1][1] + 20) for o in same)
    junction = bool(addition.novel_introns) and all(
        any(spanning(o, d - 20, a + 20) for o in same) for d, a in addition.novel_introns)
    covered = bool(same)
    return {"chain_callable": chain, "junction_callable": junction,
            "locus_covered": covered, "uncovered": not covered,
            "strand_ambiguous_coverage": any(overlaps(o, addition) and o.strand is None
                                             for o in observations),
            "callability": "chain-callable" if chain else "junction-callable" if junction
                           else "locus-covered" if covered else "uncovered"}


def chain_witness(addition, obs):
    if not addition.introns or obs.strand != addition.strand or not overlaps(obs, addition):
        return False
    calls = [j for j in obs.junctions if j.raw[0] <= addition.cds_end and j.raw[1] >= addition.cds_start]
    if tuple(j.corrected for j in calls) != addition.introns or not all(j.accepted for j in calls):
        return False
    first, last = addition.introns[0][0], addition.introns[-1][1]
    # Span alone could count a flank hidden inside a different intron. Chain anchors
    # have to be in the terminal aligned blocks, as required by §6/A16.
    raw_first, raw_last = calls[0].raw[0], calls[-1].raw[1]
    return (any(s <= first - 20 and e >= raw_first - 1 for s, e in obs.alignment.blocks) and
            any(s <= raw_last + 1 and e >= last + 20 for s, e in obs.alignment.blocks))


def normalize_clone(value):
    value = re.sub(r"(?:[\s_.:/-]+(?:5['′]?|3['′]?|forward|reverse|fwd|rev))$", "",
                   value.strip().lower())
    return re.sub(r"[^a-z0-9]", "", value)


def pcr_components(pcr):
    """Connected candidates are diagnostic objects, never automatically molecule units."""
    for key, group in sorted(pcr.items(), key=lambda item: repr(item[0])):
        group = sorted(group, key=lambda o: (o.alignment.start, o.alignment.end, o.run, o.alignment.read))
        neighbours = [set([i]) for i in range(len(group))]
        for i, o in enumerate(group):
            for j in range(i + 1, len(group)):
                p = group[j]
                if p.alignment.start - o.alignment.start > 10:
                    break
                if abs(p.alignment.end - o.alignment.end) <= 10:
                    neighbours[i].add(j)
                    neighbours[j].add(i)
        visited = set()
        for i in range(len(group)):
            if i in visited:
                continue
            component, pending = set(), [i]
            while pending:
                j = pending.pop()
                if j not in component:
                    component.add(j)
                    pending.extend(neighbours[j] - component)
            visited.update(component)
            members = [group[j] for j in sorted(component)]
            yield key, members, all(neighbours[j] == component for j in component)


def pcr_diagnostics(observations, additions, specs):
    """Count non-clique candidates without assigning units, scoring, or raising."""
    pcr = defaultdict(list)
    for o in observations:
        if (o.source == "ONT" and o.metadata.get("protocol") == "cDNA"
                and o.metadata.get("umi_status") == "absent"):
            key = (o.species, o.assembly, o.source, o.library,
                   o.alignment.contig, o.strand, o.chain)
            pcr[key].append(o)
    components = list(pcr_components(pcr))
    def counts(groups):
        return dict(candidate_equivalence_groups=len(groups),
                    non_clique_groups=sum(not clique for _, _, clique in groups))
    runs = []
    for spec in specs:
        groups = [g for g in components if any(
            (o.dataset, o.run) == (spec["dataset"], spec["run"]) for o in g[1])]
        runs.append(dict(dataset=spec["dataset"], run=spec["run"], arm=spec["arm"], **counts(groups)))
    per_addition = []
    for a in additions:
        groups = [g for g in components if any(overlaps(o, a) and o.strand == a.strand for o in g[1])]
        per_addition.append(dict(addition_id=a.addition_id, **counts(groups)))
    return dict(**counts(components), per_run=runs, per_addition=per_addition,
                counting_rule="Global same-library candidates; counted once per run containing a member and once per same-strand overlapping addition. Counts across runs/additions are not additive.")


def resolve_accession_aliases(observations):
    """Map C0 accession aliases to a canonical stem and fail closed on conflicting alias definitions."""
    alias_to_canon = {}
    for o in observations:
        if o.source not in ("EST", "FL-cDNA"):
            continue
        m = o.metadata
        acc = m.get("canonical_accession") or m.get("accession", o.alignment.read)
        match = re.fullmatch(r"(.+?)(?:\.(\d+))?", acc)
        require(match is not None, f"{o.alignment.read}: malformed accession {acc!r}")
        canon_stem = match[1]
        aliases = list(m.get("accession_aliases") or [])
        raw_acc = m.get("accession", o.alignment.read)
        if raw_acc != acc:
            aliases.append(raw_acc)
        for alias in aliases:
            am = re.fullmatch(r"(.+?)(?:\.(\d+))?", alias)
            require(am is not None, f"{o.alignment.read}: malformed accession alias {alias!r}")
            akey = (o.species, o.source, am[1])
            prev = alias_to_canon.get(akey)
            if prev is not None and prev != canon_stem:
                raise EvidenceError(f"C0 accession alias conflict for {akey}: {prev} vs {canon_stem}")
            alias_to_canon[akey] = canon_stem
    return alias_to_canon


def validate_clone_library_provenance(observations):
    """Refuse conflicting clone->library or library->BioProject mappings across observations."""
    clone_libs = {}
    lib_bps = {}
    for o in observations:
        if o.source in ("EST", "FL-cDNA"):
            clone = normalize_clone(o.metadata.get("clone", ""))
            if clone:
                ck = (o.species, o.source, clone)
                prev = clone_libs.get(ck)
                if prev is not None and prev != o.library:
                    raise EvidenceError(f"C0 clone/library conflict for {ck}: {prev} vs {o.library}")
                clone_libs[ck] = o.library
        if o.bioproject and o.bioproject != "unknown":
            lk = (o.species, o.source, o.library)
            prev_bp = lib_bps.get(lk)
            if prev_bp is not None and prev_bp != o.bioproject:
                raise EvidenceError(f"C0 library/BioProject conflict for {lk}: {prev_bp} vs {o.bioproject}")
            lib_bps[lk] = o.bioproject


def assign_molecules(observations, pcr_linkage="strict_clique"):
    """A11/A16 units; supports strict clique stop or explicit A16 connected-component linkage."""
    require(pcr_linkage in PCR_LINKAGE_MODES, f"unknown pcr_linkage mode: {pcr_linkage}")
    alias_to_canon = resolve_accession_aliases(observations)
    newest = {}
    for o in observations:
        if o.source in ("EST", "FL-cDNA"):
            accession = o.metadata.get("canonical_accession") or o.metadata.get("accession", o.alignment.read)
            match = re.fullmatch(r"(.+?)(?:\.(\d+))?", accession)
            stem = alias_to_canon.get((o.species, o.source, match[1]), match[1])
            version = int(match[2] or 0)
            key = (o.species, o.source, o.library, o.metadata.get("arm", "primary"), stem)
            newest[key] = max(newest.get(key, -1), version)
    retained = []
    for o in observations:
        if o.source in ("EST", "FL-cDNA"):
            accession = o.metadata.get("canonical_accession") or o.metadata.get("accession", o.alignment.read)
            match = re.fullmatch(r"(.+?)(?:\.(\d+))?", accession)
            stem = alias_to_canon.get((o.species, o.source, match[1]), match[1])
            key = (o.species, o.source, o.library, o.metadata.get("arm", "primary"), stem)
            if int(match[2] or 0) < newest[key]:
                continue
        retained.append(o)
    observations = retained
    validate_clone_library_provenance(observations)
    pcr = defaultdict(list)
    for o in observations:
        m, a = o.metadata, o.alignment
        base = (o.species, o.assembly, o.source, o.library)
        require(o.library and o.library != "unknown", f"{a.read}: missing biological library identity")
        if o.source in ("EST", "FL-cDNA"):
            clone = normalize_clone(m.get("clone", ""))
            if clone:
                key = base + ("clone", clone)
            else:
                key = base + ("signature", a.contig, o.strand, a.blocks)
        elif o.source == "PacBio":
            src_mol = m.get("source_molecule")
            require(src_mol, f"{a.read}: missing source FLNC/ZMW molecule; clusters are not units")
            require(m.get("is_cluster_consensus") is not True
                    and m.get("source_molecule_origin") not in ("polished_cluster", "subread")
                    and not re.match(r"^(?:cluster[_-]|transcript/\d+$|polished[_-])", str(src_mol), re.I),
                    f"{a.read}: PacBio polished cluster/subread {src_mol!r} is not an independent source molecule")
            key = base + ("source_molecule", src_mol)
        elif m.get("umi_status") == "present":
            require(all(m.get(k) for k in ("sample", "umi", "locus")), f"{a.read}: incomplete UMI metadata")
            key = base + ("umi", m["sample"], m["umi"], m["locus"], o.strand)
        elif m.get("protocol") == "direct_RNA":
            key = base + ("read", o.run, a.read)
        else:
            require(m.get("protocol") == "cDNA" and m.get("umi_status") == "absent",
                    f"{a.read}: unresolved ONT protocol/UMI status")
            pcr[base + (a.contig, o.strand, o.chain)].append(o)
            continue
        o.molecule = hashlib.sha256(repr(key).encode()).hexdigest()
    for key, group, clique in pcr_components(pcr):
        if not clique and pcr_linkage == "strict_clique":
            raise RuleUnresolved("A16 non-transitive 10-nt PCR equivalence: " +
                                 ", ".join(o.alignment.read for o in group))
        ends = sorted((o.alignment.start, o.alignment.end) for o in group)
        unit = hashlib.sha256(repr((key, ends[0])).encode()).hexdigest()
        for o in group:
            o.molecule = unit
            o.metadata["pcr_component_clique"] = clique
            o.metadata["pcr_component_size"] = len(group)
    return observations


def support_counts(observations):
    by_library = defaultdict(set)
    for o in observations:
        require(o.molecule, f"{o.alignment.read}: molecule units have not been assigned")
        by_library[o.library].add(o.molecule)
    source = observations[0].source if observations else None
    require(len({o.source for o in observations}) <= 1, "thresholds must be applied per source")
    units = sum(min(10, len(v)) if source in ("EST", "FL-cDNA") else len(v)
                for v in by_library.values())
    runs = len({(o.dataset, o.run) for o in observations})
    threshold = THRESHOLDS.get(source, math.inf)
    return {"raw_reads": len({(o.dataset, o.run, o.alignment.read) for o in observations}),
            "units": units, "libraries": len(by_library), "runs": runs,
            "supported": units >= threshold,
            "high_confidence": units >= threshold and (
                source in ("EST", "FL-cDNA") or runs >= 2 or
                units >= (5 if source == "ONT" else 3))}


def gene_length_bin(gene_length):
    """Map genomic locus length (nt) to frozen A37 length bin."""
    for label, lo, hi in GENE_LENGTH_BINS:
        if gene_length >= lo and (hi is None or gene_length <= hi):
            return label
    return GENE_LENGTH_BINS[-1][0]


class DiskReadIndex:
    """SQLite disk-backed index for production-scale SAM grouping and locus overlap queries."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.con = sqlite3.connect(str(self.db_path))
        self.con.execute("PRAGMA journal_mode=MEMORY")
        self.con.execute("PRAGMA synchronous=OFF")
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS sam_records ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "run_key TEXT NOT NULL, read_name TEXT NOT NULL, flag INTEGER NOT NULL, "
            "contig TEXT NOT NULL, start_pos INTEGER NOT NULL, end_pos INTEGER NOT NULL, "
            "mapq INTEGER NOT NULL, cigar TEXT NOT NULL, tags_json TEXT NOT NULL, "
            "query_length INTEGER NOT NULL, aligned_query INTEGER NOT NULL, "
            "blocks_json TEXT NOT NULL, introns_json TEXT NOT NULL)"
        )
        self.con.execute(
            "CREATE INDEX IF NOT EXISTS idx_sam_run_read ON sam_records(run_key, read_name, id)"
        )
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS observations ("
            "obs_id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "species TEXT NOT NULL, assembly TEXT NOT NULL, contig TEXT NOT NULL, "
            "start_pos INTEGER NOT NULL, end_pos INTEGER NOT NULL, strand TEXT, "
            "source TEXT NOT NULL, dataset TEXT NOT NULL, run TEXT NOT NULL, "
            "payload_json TEXT NOT NULL)"
        )
        self.con.execute(
            "CREATE INDEX IF NOT EXISTS idx_obs_locus ON observations(species, assembly, contig, start_pos, end_pos)"
        )
        self.con.commit()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        if self.con is not None:
            self.con.close()
            self.con = None

    def ingest_sam(self, run_key, alignment_path, samtools="samtools", batch_size=2048):
        """Stream SAM/BAM lines onto disk without holding the alignment file in memory."""
        batch = []
        for line in sam_lines(alignment_path, samtools):
            aln = parse_sam(line)
            if aln is None:
                continue
            batch.append((
                run_key, aln.read, aln.flag, aln.contig, aln.start, aln.end,
                aln.mapq, aln.cigar, json.dumps(aln.tags, sort_keys=True),
                aln.query_length, aln.aligned_query,
                json.dumps(aln.blocks), json.dumps(aln.introns),
            ))
            if len(batch) >= batch_size:
                self.con.executemany(
                    "INSERT INTO sam_records (run_key, read_name, flag, contig, start_pos, end_pos, "
                    "mapq, cigar, tags_json, query_length, aligned_query, blocks_json, introns_json) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                batch.clear()
        if batch:
            self.con.executemany(
                "INSERT INTO sam_records (run_key, read_name, flag, contig, start_pos, end_pos, "
                "mapq, cigar, tags_json, query_length, aligned_query, blocks_json, introns_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                batch,
            )
        self.con.commit()

    @staticmethod
    def _row_to_aln(row):
        return Alignment(
            read=row[0], flag=row[1], contig=row[2], start=row[3], mapq=row[4],
            cigar=row[5], tags=json.loads(row[6]), end=row[7],
            query_length=row[8], aligned_query=row[9],
            blocks=tuple(tuple(b) for b in json.loads(row[10])),
            introns=tuple(tuple(i) for i in json.loads(row[11])),
        )

    def iter_read_groups(self, run_key):
        """Yield (read_name, [Alignment, ...]) in sorted read order directly from SQLite."""
        cur = self.con.cursor()
        cur.execute(
            "SELECT read_name, flag, contig, start_pos, mapq, cigar, tags_json, end_pos, "
            "query_length, aligned_query, blocks_json, introns_json "
            "FROM sam_records WHERE run_key = ? ORDER BY read_name, id",
            (run_key,),
        )
        current_read = None
        group = []
        for row in cur:
            read_name = row[0]
            aln = self._row_to_aln(row)
            if current_read is not None and read_name != current_read:
                yield current_read, group
                group = []
            current_read = read_name
            group.append(aln)
        if current_read is not None:
            yield current_read, group

    def count_sam_records(self, run_key=None):
        if run_key is None:
            return self.con.execute("SELECT COUNT(*) FROM sam_records").fetchone()[0]
        return self.con.execute("SELECT COUNT(*) FROM sam_records WHERE run_key = ?", (run_key,)).fetchone()[0]

    @staticmethod
    def _serialize_obs(obs):
        return json.dumps(asdict(obs), sort_keys=True)

    @staticmethod
    def _deserialize_obs(payload_json):
        d = json.loads(payload_json)
        a = d["alignment"]
        aln = Alignment(
            read=a["read"], flag=a["flag"], contig=a["contig"], start=a["start"],
            mapq=a["mapq"], cigar=a["cigar"], tags=a["tags"], end=a["end"],
            query_length=a["query_length"], aligned_query=a["aligned_query"],
            blocks=tuple(tuple(b) for b in a["blocks"]),
            introns=tuple(tuple(i) for i in a["introns"]),
        )
        juncs = tuple(
            Junction(
                raw=tuple(j["raw"]),
                corrected=tuple(j["corrected"]) if j["corrected"] is not None else None,
                status=j["status"],
                accepted=bool(j["accepted"]),
                canonical=bool(j["canonical"]),
            )
            for j in d["junctions"]
        )
        return Observation(
            alignment=aln,
            species=d["species"],
            assembly=d["assembly"],
            source=d["source"],
            dataset=d["dataset"],
            run=d["run"],
            library=d["library"],
            bioproject=d["bioproject"],
            genotype_stratum=d["genotype_stratum"],
            annotation_independence=d["annotation_independence"],
            model_independent=bool(d["model_independent"]),
            strand=d["strand"],
            junctions=juncs,
            molecule=d.get("molecule", ""),
            metadata=d.get("metadata", {}),
            complete_5p_code=d.get("complete_5p_code"),
            complete_3p_code=d.get("complete_3p_code"),
            read_internal_code=d.get("read_internal_code"),
            completeness_meta=d.get("completeness_meta", {}),
        )

    def insert_observations(self, observations, replace=False, batch_size=2048):
        if replace:
            self.con.execute("DELETE FROM observations")
        batch = []
        for obs in observations:
            a = obs.alignment
            batch.append((
                obs.species, obs.assembly, a.contig, a.start, a.end, obs.strand,
                obs.source, obs.dataset, obs.run, self._serialize_obs(obs),
            ))
            if len(batch) >= batch_size:
                self.con.executemany(
                    "INSERT INTO observations (species, assembly, contig, start_pos, end_pos, "
                    "strand, source, dataset, run, payload_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                batch.clear()
        if batch:
            self.con.executemany(
                "INSERT INTO observations (species, assembly, contig, start_pos, end_pos, "
                "strand, source, dataset, run, payload_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                batch,
            )
        self.con.commit()

    def query_overlaps(self, addition):
        rows = self.con.execute(
            "SELECT payload_json FROM observations "
            "WHERE species = ? AND assembly = ? AND contig = ? AND start_pos <= ? AND end_pos >= ? "
            "ORDER BY obs_id",
            (addition.species, addition.assembly, addition.contig, addition.locus_end, addition.locus_start),
        ).fetchall()
        return [self._deserialize_obs(r[0]) for r in rows]

    def iter_observations(self):
        cur = self.con.cursor()
        cur.execute("SELECT payload_json FROM observations ORDER BY obs_id")
        for row in cur:
            yield self._deserialize_obs(row[0])


def score_addition(addition, observations):
    if isinstance(observations, DiskReadIndex):
        observations = observations.query_overlaps(addition)
    else:
        observations = [o for o in observations if overlaps(o, addition)]
    row = asdict(addition)
    row.update(callable_dimensions(addition, observations))
    same = [o for o in observations if o.strand == addition.strand]
    per_source = {}
    for source in SOURCES:
        obs = [o for o in same if o.source == source]
        junctions = {}
        for intron in addition.introns:
            carrying = [o for o in obs if any(j.accepted and j.corrected == intron for j in o.junctions)]
            junctions[intron] = support_counts(carrying)
        witnesses = [o for o in obs if chain_witness(addition, o)]
        count = support_counts(witnesses)
        per_source[source] = {"chain": count, "junctions": junctions}
    supported = {j for j in addition.introns if any(
        per_source[s]["junctions"][j]["supported"] for s in SOURCES)}
    novel_n = len(set(addition.novel_introns) & supported)
    novel_status = ("N/A" if not addition.novel_introns else "all" if novel_n == len(addition.novel_introns)
                    else "some" if novel_n else "none")
    reports = {}
    for reading, label in CHAIN_READINGS.items():
        complete_sources = [s for s in SOURCES if (per_source[s]["chain"]["raw_reads"] > 0
                            if label == "primary" else per_source[s]["chain"]["supported"])]
        chain_status = "complete" if complete_sources else "partial" if supported else "none"
        if any(s in ("ONT", "PacBio") for s in complete_sources):
            tier = "T1"
        elif complete_sources:
            tier = "T2"
        elif novel_status == "all":
            tier = "T3"
        elif supported:
            tier = "T4"
        elif row["chain_callable"] or row["junction_callable"]:
            tier = "T5"
        else:
            tier = "T6"
        reports[reading] = dict(label=label, chain_support=chain_status, tier=tier,
                                chain_negative=chain_status != "complete" if row["chain_callable"] else None,
                                complete_sources=complete_sources,
                                high_confidence_sources=[s for s in complete_sources
                                                         if per_source[s]["chain"]["high_confidence"]])
    row.update(chain_reading_report=reports,
               tier_disagreement=len({v["tier"] for v in reports.values()}) > 1,
               **{reading: report["chain_support"] for reading, report in reports.items()})
    row.update(novel_junction_support=novel_status,
               constituent_junction_support=bool(addition.introns) and len(supported) == len(addition.introns),
               supported_junctions=len(supported), novel_supported_junctions=novel_n,
               chain_witness_reads=sum(v["chain"]["raw_reads"] for v in per_source.values()),
               chain_units_by_source={s: per_source[s]["chain"]["units"] for s in SOURCES},
               single_record_support=any(v["chain"]["raw_reads"] == 1 for v in per_source.values()),
               annotation_independence=sorted({o.annotation_independence for o in same}),
               model_independent=all(o.model_independent for o in same) if same else None,
               junction_negative=novel_status != "all" if row["junction_callable"] else None,
               intron_count=len(addition.introns), gene_length=addition.locus_end - addition.locus_start + 1,
               chain_applicable=bool(addition.introns),
               junction_counts={s: {f"{d}-{a}": v for (d, a), v in per_source[s]["junctions"].items()}
                                for s in SOURCES})
    return row


def table_inputs(rows):
    """Numerators and denominators are exported, including empty strata (undefined rate)."""
    result = []
    dimensions = ("species", "assembly", "arm", "genotype", "scope", "control", "length_bin", "chain_reading", "chain_reading_label")
    grouped = defaultdict(list)
    for row in rows:
        for reading, label in CHAIN_READINGS.items():
            paired = dict(row, chain_reading=reading, chain_reading_label=label)
            grouped[tuple(paired[k] for k in dimensions)].append(paired)
    for key, group in sorted(grouped.items()):
        for filtered in (False, True):
            selected = [r for r in group if not filtered or r["filter_pass"]]
            for metric, eligible, callable_key, success in (
                ("chain", selected, "chain_callable", lambda r: r[r["chain_reading"]] == "complete"),
                ("novel_junction", [r for r in selected if r["novelty"] == "junction-novel"],
                 "junction_callable", lambda r: r["novel_junction_support"] == "all"),
                ("exact_CDS", selected, None, lambda r: r["exact_cds_match"]),
            ):
                for denominator in (("all", "callable") if callable_key else ("all",)):
                    cohort = [r for r in eligible if denominator == "all" or r[callable_key]]
                    n, k = len(cohort), sum(success(r) for r in cohort)
                    rate, lo, hi = wilson(k, n)
                    result.append(dict(zip(dimensions, key), filtered=filtered, metric=metric,
                                       denominator=denominator, numerator=k, n=n, rate=rate,
                                       wilson95_low=lo, wilson95_high=hi,
                                       callable_unsupported=sum(not success(r) for r in eligible
                                                                if callable_key and r[callable_key]),
                                       noncallable=sum(not r[callable_key] for r in eligible) if callable_key else None))
    return result


def score_scopes(additions, observations, run_specs):
    rows = []
    use_index = isinstance(observations, DiskReadIndex)
    for addition in additions:
        pool = observations.query_overlaps(addition) if use_index else observations
        specs = [s for s in run_specs if s["species"] == addition.species]
        sources = sorted({s["source"] for s in specs})
        has_est = any(s in ("EST", "FL-cDNA") for s in sources)
        for arm in (("primary", "min121") if has_est else ("primary",)):
            base = [o for o in pool if o.species == addition.species and
                    (o.source not in ("EST", "FL-cDNA") or o.metadata["arm"] == arm)]
            scopes = [(s, lambda o, s=s: o.source == s) for s in sources]
            scopes += [("tier1_union", lambda o: o.source in ("ONT", "PacBio")), ("union", lambda o: True)]
            scopes += [(f"run:{s['dataset']}:{s['run']}",
                        lambda o, s=s: o.dataset == s["dataset"] and o.run == s["run"])
                       for s in specs if s.get("arm", "primary") == arm or s["source"] in ("ONT", "PacBio")]
            genotypes = sorted({s["genotype_stratum"] for s in specs} | {"reference", "species_union"})
            for genotype in genotypes:
                stratum = [o for o in base if genotype == "species_union" or o.genotype_stratum == genotype]
                for scope, predicate in scopes:
                    row = score_addition(addition, [o for o in stratum if predicate(o)])
                    declared = [s for s in specs if
                                (scope == "union" or scope == s["source"] or
                                 scope == f"run:{s['dataset']}:{s['run']}" or
                                 (scope == "tier1_union" and s["source"] in ("ONT", "PacBio")))]
                    row.update(arm=arm, genotype=genotype, scope=scope,
                               declared_annotation_independence=sorted({s["annotation_independence"] for s in declared}),
                               declared_model_independence=sorted({s["model_independent"] for s in declared}),
                               length_bin="all")
                    rows.append(row)
    return rows


def a37_length_bin_tables(rows):
    """A37 per-length-bin callability, junction support, supported-chain intron counts, and gene-length distribution."""
    binned = [dict(r, length_bin=gene_length_bin(r["gene_length"])) for r in rows]
    tables = table_inputs(binned)
    dimensions = ("species", "assembly", "arm", "genotype", "scope", "control", "length_bin", "chain_reading", "chain_reading_label")
    grouped = defaultdict(list)
    for r in binned:
        for reading, label in CHAIN_READINGS.items():
            paired = dict(r, chain_reading=reading, chain_reading_label=label)
            grouped[tuple(paired[k] for k in dimensions)].append(paired)
    stats_map = {}
    for key, group in grouped.items():
        for filtered in (False, True):
            selected = [r for r in group if not filtered or r["filter_pass"]]
            for metric, eligible, callable_key, success in (
                ("chain", selected, "chain_callable", lambda r: r[r["chain_reading"]] == "complete"),
                ("novel_junction", [r for r in selected if r["novelty"] == "junction-novel"],
                 "junction_callable", lambda r: r["novel_junction_support"] == "all"),
                ("exact_CDS", selected, None, lambda r: r["exact_cds_match"]),
            ):
                for denominator in (("all", "callable") if callable_key else ("all",)):
                    cohort = [r for r in eligible if denominator == "all" or r[callable_key]]
                    lengths = [r["gene_length"] for r in cohort]
                    sup_introns = [r["intron_count"] for r in cohort if r[r["chain_reading"]] == "complete"]
                    stats_map[(key, filtered, metric, denominator)] = {
                        "mean_gene_length": (sum(lengths) / len(lengths)) if lengths else None,
                        "median_gene_length": median(lengths) if lengths else None,
                        "min_gene_length": min(lengths) if lengths else None,
                        "max_gene_length": max(lengths) if lengths else None,
                        "supported_chain_count": len(sup_introns),
                        "mean_intron_count_supported": (sum(sup_introns) / len(sup_introns)) if sup_introns else None,
                        "median_intron_count_supported": median(sup_introns) if sup_introns else None,
                        "callable_count": sum(1 for r in eligible if callable_key and r[callable_key]) if callable_key else None,
                    }
    enriched = []
    for t in tables:
        key = tuple(t[k] for k in dimensions)
        extra = stats_map[(key, t["filtered"], t["metric"], t["denominator"])]
        enriched.append({**t, **extra})
    return enriched


def load_genome(path):
    result, contig, parts = {}, None, []
    with open_text(path) as f:
        for line in f:
            if line.startswith(">"):
                if contig is not None:
                    result[contig] = "".join(parts).upper()
                contig = line[1:].split()[0]
                require(contig not in result, f"duplicate FASTA contig: {contig}")
                parts = []
            else:
                require(contig is not None, "sequence before FASTA header")
                parts.append(line.strip())
    if contig is not None:
        result[contig] = "".join(parts).upper()
    require(result and all(result.values()), "empty reference sequence")
    return result


def read_roles(paths):
    roles = {}
    for path in paths:
        with open(path) as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields = set(reader.fieldnames or [])
            require({"dataset", "run", "species", "role"} <= fields,
                    f"{path}: role manifest missing required columns")
            for row in reader:
                key = (row["dataset"], row["run"])
                require(key not in roles, f"duplicate dataset/run role: {key}")
                require(row["role"] in VALID_ROLES, f"unknown role: {key}")
                if "validation_only" in fields and row["validation_only"] != "":
                    val_str = row["validation_only"].lower()
                    require(val_str in ("true", "false"),
                            f"{key}: invalid validation_only flag {row['validation_only']!r}")
                    if row["role"] == "b1_validation_only":
                        require(val_str == "true", f"{key}: b1_validation_only cannot have validation_only=false")
                    elif row["role"] == "c2_training_eligible":
                        require(val_str == "false", f"{key}: c2_training_eligible cannot have validation_only=true")
                if "b6_score" in fields and row["b6_score"] != "":
                    score_str = row["b6_score"].lower()
                    require(score_str in ("true", "false"), f"{key}: invalid b6_score flag")
                    if score_str == "true":
                        require(row["role"] != "c2_training_eligible",
                                f"{key}: b6_score=true conflicts with c2_training_eligible")
                roles[key] = row
    return roles


def require_training_eligible(role, metadata=None, population=None):
    """Fail closed if validation_only, b6_score, excluded, or held-out evidence enters training."""
    rname = role["role"] if isinstance(role, dict) else role
    require(rname != "b1_validation_only",
            f"validation_only evidence refused for training: {role}")
    require(rname == "c2_training_eligible",
            f"non-training role {rname!r} refused for training: {role}")
    if isinstance(role, dict):
        require(str(role.get("validation_only", "false")).lower() != "true",
                f"validation_only=true refused for training: {role}")
        require(str(role.get("b6_score", "false")).lower() != "true",
                f"b6_score=true refused for training: {role}")
    if metadata is not None:
        require(metadata.get("validation_only") is not True,
                "observation with validation_only=True refused for training")
        require(metadata.get("molecule_state") not in ("never", "excluded_heldout"),
                f"observation with molecule_state={metadata.get('molecule_state')!r} refused for training")
    if population is not None:
        require(population in ("train_track", "valid_track"),
                f"completeness population {population!r} refused for training")


def observation_from_records(records, spec, metadata, genome, role, *, mapq=20, allow_equal_best=False):
    rejection = alignment_rejection(records, mapq=mapq, allow_equal_best=allow_equal_best)
    if rejection:
        return None, rejection
    aln = next(r for r in records if not r.flag & (4 | 0x900))
    require(aln.read in metadata, f"{spec['run']}/{aln.read}: missing C0 read metadata")
    meta = dict(metadata[aln.read])
    required = ("library", "bioproject", "genotype_stratum", "ingestion_qc_pass", "mapping_ambiguous")
    require(all(k in meta for k in required), f"{aln.read}: missing metadata: {', '.join(k for k in required if k not in meta)}")
    require(type(meta["ingestion_qc_pass"]) is bool and type(meta["mapping_ambiguous"]) is bool,
            f"{aln.read}: QC states must be booleans, not missing/unknown")
    if not meta["ingestion_qc_pass"]:
        require(meta.get("ingestion_qc_reason"), f"{aln.read}: QC failure needs a reason")
        return None, "ingestion:" + meta["ingestion_qc_reason"]
    if meta["mapping_ambiguous"] and not allow_equal_best:
        return None, "mapping_ambiguous_family_only"
    edits = parse_cs(aln)
    matches = sum(e.length for e in edits if e.op in ":=")
    errors = sum(e.length for e in edits if e.op in "*+-")
    identity = matches / (matches + errors)
    aligned_fraction = aln.aligned_query / aln.query_length
    source = spec["source"]
    training = role["role"] == "c2_training_eligible"
    if training or source in ("EST", "FL-cDNA"):
        if aligned_fraction < .80:
            return None, "aligned_fraction"
        floor = (.98 if source == "PacBio" else .95) if training else .90
        if identity < floor:
            return None, "identity"
    if source in ("EST", "FL-cDNA"):
        require(type(meta.get("post_trim_length")) is int, f"{aln.read}: missing post_trim_length")
        if meta["post_trim_length"] < (121 if spec["arm"] == "min121" else 100):
            return None, "length_floor"
        if errors / (matches + errors) > .08:
            return None, "est_divergence"
        if any(not 20 <= a - d + 1 <= 200000 for d, a in aln.introns):
            return None, "est_intron_length"
    require(meta["genotype_stratum"] in ("reference", "known_nonreference", "hybrid_pooled", "unknown"),
            f"{aln.read}: invalid genotype stratum")
    if spec["species"] == "Zmays" and meta["genotype_stratum"] != "reference":
        if errors / (matches + errors) > .08:
            return None, "maize_nonreference_divergence"
        require(type(meta.get("paralog_competes")) is bool, f"{aln.read}: missing paralog competition audit")
        if meta["paralog_competes"]:
            require(type(meta.get("allele_discriminating_matches_100nt")) is int,
                    f"{aln.read}: missing allele-discriminating match audit")
            if meta["allele_discriminating_matches_100nt"] < 2:
                return None, "maize_allele_ambiguity"
    strand = transcript_strand(aln, spec["uf"], meta.get("oriented_genomic_strand"))
    calls = call_junctions(aln, genome, strand, source)
    if training:
        calls = tuple(Junction(j.raw, j.corrected, j.status if j.canonical else "training_noncanonical",
                               j.accepted and j.canonical, j.canonical) for j in calls)
    if role["role"] == "b1_validation_only" or str(role.get("validation_only", "")).lower() == "true":
        meta["validation_only"] = True
    if role.get("set_label") and "set_label" not in meta:
        meta["set_label"] = role["set_label"]
    meta.update(arm=spec.get("arm", "primary"), aligned_fraction=aligned_fraction, identity=identity)
    return Observation(aln, spec["species"], spec["assembly"], source, spec["dataset"], spec["run"],
                       meta["library"], meta["bioproject"], meta["genotype_stratum"],
                       spec["annotation_independence"], spec["model_independent"], strand, calls,
                       metadata=meta), None


def load_run(spec, metadata, genome, role, samtools="samtools", *, index=None, mapq=20, allow_equal_best=False):
    # Name grouping must precede the primary-only filter, or a later supplementary
    # record cannot invalidate a primary already counted. No SAM is written to disk.
    observations, rejected = [], Counter()
    if index is not None:
        run_key = f"{spec['dataset']}:{spec['run']}:{spec.get('arm', 'primary')}"
        if index.count_sam_records(run_key) == 0:
            index.ingest_sam(run_key, spec["alignment"], samtools)
        raw_reads = 0
        for _read, recs in index.iter_read_groups(run_key):
            raw_reads += 1
            observation, reason = observation_from_records(
                recs, spec, metadata, genome, role, mapq=mapq, allow_equal_best=allow_equal_best)
            if reason:
                rejected[reason] += 1
            else:
                observations.append(observation)
    else:
        groups = defaultdict(list)
        for line in sam_lines(spec["alignment"], samtools):
            aln = parse_sam(line)
            if aln is not None:
                groups[aln.read].append(aln)
        raw_reads = len(groups)
        for read in sorted(groups):
            observation, reason = observation_from_records(
                groups[read], spec, metadata, genome, role, mapq=mapq, allow_equal_best=allow_equal_best)
            if reason:
                rejected[reason] += 1
            else:
                observations.append(observation)
    return observations, {"raw_reads": raw_reads, "accepted_reads": len(observations),
                          "rejections": dict(sorted(rejected.items()))}


def _validate_completeness_record(rec):
    if rec.get("assumed_from_reference") in (True, "true", "True", 1, "1"):
        raise EvidenceError("assumed_from_reference completeness rows cannot be pooled with read completeness")
    c5 = rec.get("complete_5p_code")
    c3 = rec.get("complete_3p_code")
    ci = rec.get("read_internal_code")
    require(c5 in VALID_5P_CODES, f"invalid complete_5p_code {c5!r}; expected {VALID_5P_CODES}")
    require(c3 in VALID_3P_CODES, f"invalid complete_3p_code {c3!r}; expected {VALID_3P_CODES}")
    require(ci in VALID_INTERNAL_CODES, f"invalid read_internal_code {ci!r}; expected {VALID_INTERNAL_CODES}")
    return {
        "population": rec.get("population"),
        "species": rec.get("species"),
        "source": (rec.get("source") or "").lower(),
        "alignment_id": rec.get("alignment_id"),
        "read_name": rec.get("read_name"),
        "molecule_id": rec.get("molecule_id"),
        "dataset": rec.get("dataset"),
        "run": rec.get("run"),
        "complete_5p_code": c5,
        "complete_3p_code": c3,
        "read_internal_code": ci,
        "five_basis": rec.get("five_basis"),
        "three_basis": rec.get("three_basis"),
        "internal_basis": rec.get("internal_basis"),
        "internal_priming_suspect": bool(rec.get("internal_priming_suspect", False))
        if isinstance(rec.get("internal_priming_suspect"), bool)
        else str(rec.get("internal_priming_suspect", "false")).lower() == "true",
        "tss_cluster_id": rec.get("tss_cluster_id"),
        "tes_cluster_id": rec.get("tes_cluster_id"),
    }


_AMBIGUOUS_COMPLETENESS = object()


def _index_completeness_records(records, cluster_counts=None):
    by_key = {}
    for raw in records:
        rec = _validate_completeness_record(raw)
        ds, run = rec.get("dataset"), rec.get("run")
        sp, src = rec.get("species"), rec.get("source")
        src_aliases = [src] + (["fl-cdna"] if src == "est" else [])
        idents = list(dict.fromkeys(x for x in (rec.get("alignment_id"), rec.get("read_name")) if x))
        for ident in idents:
            if ds and run:
                key = ("run", ds, run, ident)
                if key in by_key and by_key[key] != rec:
                    raise EvidenceError(f"conflicting duplicate C0 completeness record for {key}")
                by_key[key] = rec
            elif sp and src:
                for sa in src_aliases:
                    key = ("sp", sp, sa, ident)
                    if key in by_key:
                        if by_key[key] != rec:
                            by_key[key] = _AMBIGUOUS_COMPLETENESS
                    else:
                        by_key[key] = rec
    return {"by_key": by_key, "cluster_counts": cluster_counts or {}}


def load_completeness_codes(path, population="score"):
    """Load C0 completeness codes (5C/5I, 3C/3I, IC/IP/IM/IX) from b6_completeness DuckDB or JSON/TSV."""
    require(population in COMPLETENESS_POPULATIONS,
            f"completeness population {population!r} must be one of {COMPLETENESS_POPULATIONS}")
    path = Path(path)
    if str(path).endswith((".db", ".duckdb")):
        import duckdb

        con = duckdb.connect(str(path), read_only=True)
        try:
            tables = {r[0] for r in con.execute(
                "SELECT table_name FROM information_schema.tables").fetchall()}
            require("completeness" in tables, f"{path}: missing completeness table")
            if "completeness_meta" in tables:
                meta = dict(con.execute("SELECT key, value FROM completeness_meta").fetchall())
                if "policy" in meta:
                    pol = meta["policy"]
                    try:
                        pol = json.loads(pol)
                    except (TypeError, ValueError):
                        pass
                    require(pol == "computed_post_c0_v1",
                            f"{path}: unexpected completeness policy {pol!r}")
            cols = {r[0] for r in con.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'completeness'").fetchall()}
            select_cols = [
                "population", "species", "source", "alignment_id", "molecule_id",
                "dataset", "run", "complete_5p_code", "complete_3p_code", "read_internal_code",
                "five_basis", "three_basis", "internal_basis", "internal_priming_suspect",
                "tss_cluster_id", "tes_cluster_id",
            ]
            for opt in ("read_name", "assumed_from_reference"):
                if opt in cols:
                    select_cols.append(opt)
            rows = con.execute(
                f"SELECT {', '.join(select_cols)} FROM completeness WHERE population = ? ORDER BY alignment_id",
                [population],
            ).fetchall()
            records = [dict(zip(select_cols, row)) for row in rows]
            cluster_counts = {}
            if "tss_cluster" in tables:
                for sp, n in con.execute(
                        "SELECT species, COUNT(*) FROM tss_cluster WHERE population = ? GROUP BY species",
                        [population]).fetchall():
                    cluster_counts.setdefault(sp, {})["tss"] = int(n)
            if "tes_cluster" in tables:
                for sp, n in con.execute(
                        "SELECT species, COUNT(*) FROM tes_cluster WHERE population = ? GROUP BY species",
                        [population]).fetchall():
                    cluster_counts.setdefault(sp, {})["tes"] = int(n)
        finally:
            con.close()
        return _index_completeness_records(records, cluster_counts)
    if str(path).endswith(".tsv"):
        with open(path, newline="") as fh:
            raw_records = list(csv.DictReader(fh, delimiter="\t"))
        filtered = []
        for rec in raw_records:
            if rec.get("population"):
                if rec["population"] != population:
                    continue
            filtered.append(rec)
        return _index_completeness_records(filtered)
    if str(path).endswith(".jsonl"):
        raw_records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            if "population" in payload:
                require(payload["population"] == population,
                        f"{path}: completeness population {payload['population']!r} != {population!r}")
            raw_records = payload.get("records", [])
            cluster_counts = payload.get("cluster_counts", {})
        else:
            raw_records = payload
            cluster_counts = {}
        filtered = [r for r in raw_records if not r.get("population") or r.get("population") == population]
        return _index_completeness_records(filtered, cluster_counts)
    filtered = [r for r in raw_records if not r.get("population") or r.get("population") == population]
    return _index_completeness_records(filtered)


def attach_completeness_codes(observations, completeness_data=None, *, require_all=False):
    """Attach and validate C0 completeness codes (5C/5I, 3C/3I, IC/IP/IM/IX) on observations."""
    by_key = completeness_data.get("by_key", {}) if completeness_data is not None else {}
    for o in observations:
        rec = None
        if completeness_data is not None:
            aid = o.metadata.get("alignment_id")
            src = o.source.lower()
            candidates = []
            if aid:
                candidates.append(("run", o.dataset, o.run, aid))
            candidates.append(("run", o.dataset, o.run, o.alignment.read))
            if aid:
                candidates.append(("sp", o.species, src, aid))
            candidates.append(("sp", o.species, src, o.alignment.read))
            for k in candidates:
                if k in by_key:
                    found = by_key[k]
                    if found is _AMBIGUOUS_COMPLETENESS:
                        raise EvidenceError(
                            f"{o.dataset}/{o.run}/{o.alignment.read}: ambiguous C0 completeness key {k}")
                    rec = found
                    break
        elif any(k in o.metadata for k in ("complete_5p_code", "complete_3p_code", "read_internal_code")):
            rec = _validate_completeness_record({
                "species": o.species,
                "source": o.source.lower(),
                "dataset": o.dataset,
                "run": o.run,
                "alignment_id": o.metadata.get("alignment_id", o.alignment.read),
                **o.metadata,
            })
        if rec is None:
            if require_all:
                raise EvidenceError(f"{o.dataset}/{o.run}/{o.alignment.read}: missing C0 completeness code")
            continue
        if o.metadata.get("set_label") == "A-CCS23" or rec.get("three_basis") == "a_ccs23_never_3prime":
            require(rec["complete_3p_code"] == "3I",
                    f"{o.alignment.read}: A-CCS23 cannot carry 3C completeness code")
        o.complete_5p_code = rec["complete_5p_code"]
        o.complete_3p_code = rec["complete_3p_code"]
        o.read_internal_code = rec["read_internal_code"]
        o.completeness_meta = {
            "five_basis": rec.get("five_basis"),
            "three_basis": rec.get("three_basis"),
            "internal_basis": rec.get("internal_basis"),
            "internal_priming_suspect": rec.get("internal_priming_suspect", False),
            "tss_cluster_id": rec.get("tss_cluster_id"),
            "tes_cluster_id": rec.get("tes_cluster_id"),
        }
    return observations


def s12d_completeness_table(observations, qc=None, cluster_counts=None):
    """Table S12d: per species x source x protocol x library completeness QC (never pooled across protocols)."""
    grouped = defaultdict(list)
    for o in observations:
        if o.complete_5p_code is None:
            continue
        proto = o.metadata.get("protocol", "unknown")
        grouped[(o.species, o.source, proto, o.library)].append(o)
    rows = []
    for (species, source, protocol, library), group in sorted(grouped.items()):
        n = len(group)
        units = len({o.molecule for o in group if o.molecule}) or n
        c5c = sum(o.complete_5p_code == "5C" for o in group)
        c3c = sum(o.complete_3p_code == "3C" for o in group)
        tail_pos = sum(o.completeness_meta.get("three_basis") == "polya" for o in group)
        ip_susp = sum(bool(o.completeness_meta.get("internal_priming_suspect")) for o in group)
        tss_ids = {o.completeness_meta.get("tss_cluster_id") for o in group if o.completeness_meta.get("tss_cluster_id")}
        tes_ids = {o.completeness_meta.get("tes_cluster_id") for o in group if o.completeness_meta.get("tes_cluster_id")}
        aligned_fracs = [o.metadata["aligned_fraction"] for o in group if "aligned_fraction" in o.metadata]
        a_ccs23_excluded = any(
            o.metadata.get("set_label") == "A-CCS23"
            or o.completeness_meta.get("three_basis") == "a_ccs23_never_3prime"
            for o in group
        )
        rows.append({
            "species": species,
            "source": source,
            "protocol": protocol,
            "library": library,
            "runs": sorted({f"{o.dataset}:{o.run}" for o in group}),
            "accepted_reads": n,
            "molecule_units": units,
            "pcr_compression_ratio": n / units if units else None,
            "count_5C": c5c,
            "count_5I": n - c5c,
            "count_3C": c3c,
            "count_3I": n - c3c,
            "count_IC": sum(o.read_internal_code == "IC" for o in group),
            "count_IP": sum(o.read_internal_code == "IP" for o in group),
            "count_IM": sum(o.read_internal_code == "IM" for o in group),
            "count_IX": sum(o.read_internal_code == "IX" for o in group),
            "tail_positive_fraction": tail_pos / n if n else None,
            "internal_priming_suspect_fraction": ip_susp / n if n else None,
            "tss_cluster_count": len(tss_ids),
            "tes_cluster_count": 0 if a_ccs23_excluded else len(tes_ids),
            "median_aligned_fraction": median(aligned_fracs) if aligned_fracs else None,
            "a_ccs23_tes_excluded": a_ccs23_excluded,
        })
    return rows


def p2_summary_table(additions, config=None, checked_fn=None):
    """P2 out-of-sample filter summary: exact-CDS precision before/after F, retained matches, and alt recall."""
    real_adds = [a for a in additions if a.control == "addition"]
    if not real_adds:
        return []
    alt_totals = {}
    if config and "p2_reference_alternatives" in config:
        entry = config["p2_reference_alternatives"]
        if isinstance(entry, dict) and {"path", "sha256"} <= set(entry) and checked_fn is not None:
            alt_totals = json.loads(checked_fn(entry).read_text())
        elif isinstance(entry, dict):
            alt_totals = entry
    rows = []
    by_sp = defaultdict(list)
    for a in real_adds:
        by_sp[a.species].append(a)
    for sp, group in sorted(by_sp.items()):
        total_before = len(group)
        filtered = [a for a in group if a.filter_pass]
        total_after = len(filtered)
        matches_before = sum(a.exact_cds_match for a in group)
        matches_after = sum(a.exact_cds_match for a in filtered)
        prec_before, p_lo_b, p_hi_b = wilson(matches_before, total_before)
        prec_after, p_lo_a, p_hi_a = wilson(matches_after, total_after)
        ref_alt_total = alt_totals.get(sp)
        if isinstance(ref_alt_total, int) and ref_alt_total > 0:
            rec_before, _, _ = wilson(matches_before, ref_alt_total)
            rec_after, _, _ = wilson(matches_after, ref_alt_total)
            rec_delta = rec_after - rec_before
        else:
            rec_before = rec_after = rec_delta = None
        rows.append({
            "species": sp,
            "additions_unfiltered": total_before,
            "additions_filtered": total_after,
            "matches_before_filter": matches_before,
            "matches_after_filter": matches_after,
            "retained_match_fraction": (matches_after / matches_before) if matches_before else None,
            "precision_before": prec_before,
            "precision_before_ci_low": p_lo_b,
            "precision_before_ci_high": p_hi_b,
            "precision_after": prec_after,
            "precision_after_ci_low": p_lo_a,
            "precision_after_ci_high": p_hi_a,
            "total_reference_alternatives": ref_alt_total if isinstance(ref_alt_total, int) else None,
            "recall_before": rec_before,
            "recall_after": rec_after,
            "recall_delta": rec_delta,
        })
    return rows


def score_a7_sensitivities(additions, specs, metadata_by_run, genome, roles,
                          samtools="samtools", index=None, pcr_linkage="strict_clique"):
    """A7 MAPQ>=10 and equal-best placement sensitivity summaries (never replace primary outcomes)."""
    real_adds = [a for a in additions if a.control == "addition"]
    if not real_adds:
        return []
    out = []
    for arm_name, mapq_val, allow_eb in (("mapq10", 10, False), ("equal_best_placement", 20, True)):
        sens_obs = []
        run_stats = []
        for spec in specs:
            key = (spec["dataset"], spec["run"])
            run_key = (spec["dataset"], spec["run"], spec.get("arm", "primary"))
            got, stats = load_run(
                spec, metadata_by_run[run_key], genome, roles[key], samtools,
                index=index, mapq=mapq_val, allow_equal_best=allow_eb,
            )
            sens_obs.extend(got)
            run_stats.append((spec, stats))
        try:
            sens_obs = assign_molecules(sens_obs, pcr_linkage=pcr_linkage)
            pcr_stopped = False
        except RuleUnresolved:
            pcr_stopped = True
        for spec, stats in run_stats:
            run_obs = [o for o in sens_obs if o.dataset == spec["dataset"] and o.run == spec["run"]
                       and o.metadata.get("arm") == spec.get("arm", "primary")]
            complete_hits = 0
            if not pcr_stopped:
                for add in real_adds:
                    if add.species == spec["species"] and any(chain_witness(add, o) for o in run_obs):
                        complete_hits += 1
            out.append({
                "sensitivity_arm": arm_name,
                "species": spec["species"],
                "dataset": spec["dataset"],
                "run": spec["run"],
                "source": spec["source"],
                "arm": spec.get("arm", "primary"),
                "raw_reads": stats["raw_reads"],
                "accepted_reads": stats["accepted_reads"],
                "additions_single_read_complete": complete_hits if not pcr_stopped else None,
                "pcr_non_clique_stopped": pcr_stopped,
            })
    return out


def reconcile_manifest(roles, specs, additions, config):
    """Verify every b1_validation_only run for active species is declared or explicitly excluded."""
    active_species = sorted({a.species for a in additions} | {s["species"] for s in specs})
    run_keys = {(s["dataset"], s["run"]) for s in specs}
    excluded_cfg = config.get("excluded_runs", [])
    excluded_map = {}
    for item in excluded_cfg:
        require(isinstance(item, dict) and item.get("dataset") and item.get("run") and item.get("reason"),
                "each excluded_runs entry requires dataset, run, and non-empty reason")
        ekey = (item["dataset"], item["run"])
        require(ekey in roles, f"excluded_runs entry not in role manifest: {ekey}")
        require(ekey not in run_keys, f"run {ekey} listed in both runs and excluded_runs")
        require(ekey not in excluded_map, f"duplicate excluded_runs entry: {ekey}")
        excluded_map[ekey] = item["reason"]
    unaccounted = []
    for key, r in sorted(roles.items()):
        if r["species"] in active_species and r["role"] == "b1_validation_only":
            if key not in run_keys and key not in excluded_map:
                unaccounted.append(key)
    require(not unaccounted, f"manifest reconciliation failed: unaccounted b1_validation_only run(s): {unaccounted}")
    for spec in specs:
        role = roles[(spec["dataset"], spec["run"])]
        if role.get("source"):
            require(role["source"] == spec["source"], f"manifest source mismatch: {(spec['dataset'], spec['run'])}")
        if role.get("genotype_stratum"):
            require(role["genotype_stratum"] == spec["genotype_stratum"],
                    f"manifest genotype_stratum mismatch: {(spec['dataset'], spec['run'])}")
    return {"active_species": active_species, "declared_runs": len(run_keys),
            "excluded_runs": [{"dataset": k[0], "run": k[1], "reason": v} for k, v in sorted(excluded_map.items())]}


def verify_reference_binding(config, genome, genome_path, additions):
    """Verify frozen-reference MD5/SHA256 identity binding, assembly, and contig availability."""
    genome_entry = config["genome"]
    expected_md5 = genome_entry.get("md5")
    binding = config.get("reference_binding")
    if binding is not None:
        require(isinstance(binding, dict), "reference_binding must be a mapping")
        require(binding.get("assembly") == config["assembly"], "reference_binding assembly mismatch")
        if binding.get("fasta_md5"):
            if expected_md5 is not None:
                require(expected_md5 == binding["fasta_md5"], "genome md5 vs reference_binding mismatch")
            expected_md5 = binding["fasta_md5"]
        if binding.get("fasta_sha256"):
            require(genome_entry["sha256"] == binding["fasta_sha256"], "genome sha256 vs reference_binding mismatch")
        if "expected_contigs" in binding:
            missing = set(binding["expected_contigs"]) - set(genome)
            require(not missing, f"reference FASTA missing expected contigs: {sorted(missing)}")
        if "contig_aliases" in binding:
            for alias, target in binding["contig_aliases"].items():
                require(target in genome, f"contig alias {alias!r} -> {target!r} missing from FASTA")
    require(bool(expected_md5), "B1 frozen-reference binding requires genome md5")
    actual_md5 = digest(genome_path, "md5")
    require(actual_md5 == expected_md5, f"frozen reference MD5 mismatch: {actual_md5} != {expected_md5}")
    missing_contigs = sorted({a.contig for a in additions if a.contig not in genome})
    require(not missing_contigs, f"genome missing addition contigs: {missing_contigs}")
    return {"assembly": config["assembly"], "fasta_md5": actual_md5,
            "fasta_sha256": genome_entry["sha256"], "contigs": len(genome)}


def verify_a4_attestations(gate, additions):
    """Require per-species A4 QC gate attestation (>=95% agreement, 2000 loci, seed 123, exclusions)."""
    species_needed = sorted({a.species for a in additions})
    per_species = gate.get("per_species")
    if per_species is None:
        require(len(species_needed) == 1 and gate.get("species") == species_needed[0],
                f"A4 QC gate missing per-species attestation for {species_needed}")
        per_species = {species_needed[0]: gate}
    attested = {}
    for sp in species_needed:
        require(sp in per_species, f"A4 QC gate missing attestation for species {sp}")
        att = per_species[sp]
        require(att.get("passed") is True, f"A4 pre-addition QC gate is not passed for {sp}")
        require(att.get("seed") == 123 and att.get("loci") == 2000,
                f"A4 QC gate requires 2,000 loci, seed 123 for {sp}")
        require(att.get("agreement", 0) >= .95, f"A4 canonical EST agreement below 95% for {sp}")
        require(att.get("excludes_addition_loci") is True,
                f"A4 QC gate must attest exclusion of addition loci for {sp}")
        if sp == "Athaliana":
            require(att.get("excludes_strict_holdout") is True,
                    "A4 QC gate must attest exclusion of strict held-out A. thaliana loci")
        attested[sp] = {"loci": att["loci"], "seed": att["seed"], "agreement": att["agreement"]}
    return attested


def verify_p4_controls(additions, config, checked_fn=None):
    """Verify P4 positive controls (>=500 distinct reference-alt controls, seed 123)."""
    positives = [a for a in additions if a.control == "positive"]
    require(len(positives) >= 500, "P4 requires at least 500 frozen reference alternatives")
    require(config.get("positive_control_seed") == 123, "P4 sampling seed must be 123")
    require(all(a.novelty == "reference-alt" for a in positives),
            "P4 positive controls must have novelty='reference-alt'")
    distinct = {(a.species, a.locus_id, a.contig, a.strand, a.introns) for a in positives}
    require(len(distinct) == len(positives),
            "P4 positive controls contain duplicate locus/intron structures")
    if "p4_manifest" in config and checked_fn is not None:
        manifest = json.loads(checked_fn(config["p4_manifest"]).read_text())
        require(manifest.get("seed") == 123, "P4 manifest sampling seed must be 123")
        require(manifest.get("n_sampled") == len(positives), "P4 manifest count mismatch")
        if "addition_ids" in manifest:
            require(set(manifest["addition_ids"]) == {a.addition_id for a in positives},
                    "P4 manifest IDs do not match positive controls")
    return {"n_positive_controls": len(positives), "seed": 123, "distinct_structures": len(distinct)}


def verify_p5_decoys(additions, genome):
    """Verify 1-to-1 +9-nt shifted intron correspondence between additions and P5 negative decoys."""
    real_adds = [a for a in additions if a.control == "addition"]
    negatives = [a for a in additions if a.control == "negative"]
    require(real_adds, "P5 requires at least one addition")
    require(len(negatives) == len(real_adds), "P5 requires one frozen +9-nt decoy per addition")
    by_expected = defaultdict(list)
    for neg in negatives:
        by_expected[(neg.species, neg.assembly, neg.locus_id, neg.contig, neg.strand, neg.introns)].append(neg)
    canonical_count = 0
    for add in real_adds:
        shifted = tuple((d + 9, ac + 9) for d, ac in add.introns)
        key = (add.species, add.assembly, add.locus_id, add.contig, add.strand, shifted)
        bucket = by_expected.get(key)
        require(bucket, f"P5 +9-nt decoy missing or unshifted for addition {add.addition_id} (expected {shifted})")
        neg = bucket.pop(0)
        if neg.introns and all(canonical(genome, neg.contig, intr, neg.strand) for intr in neg.introns):
            canonical_count += 1
    return {
        "total_decoys": len(real_adds),
        "canonical_decoys": canonical_count,
        "noncanonical_flagged_decoys": len(real_adds) - canonical_count,
    }


def write_csv(path, rows):
    require(rows, f"refusing empty table without schema: {path}")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, separators=(",", ":"))
                             if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--samtools", default="samtools")
    args = parser.parse_args(argv)
    try:
        execute(args.config, args.out, args.samtools)
    except (EvidenceError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"evidence scorer stopped: {exc}", file=sys.stderr)
        return 2
    return 0


def execute(config_path, output, samtools="samtools"):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    require(config.get("schema") == "b1-evidence-v1", "config requires schema b1-evidence-v1")
    root = config_path.parent
    output = Path(output).resolve()
    live_tree = Path("/data/gpfs/assoc/pgl/data/Transgenic/evidence").resolve()
    require(output != live_tree and live_tree not in output.parents,
            "output must not be under the live evidence tree")
    require(not output.exists(), f"output already exists: {output}; use a new output directory")
    hashes = {str(config_path): digest(config_path), str(Path(__file__).resolve()): digest(__file__)}

    def checked(entry):
        require(isinstance(entry, dict) and set(entry) >= {"path", "sha256"},
                "each input requires path and frozen sha256")
        path = (root / entry["path"]).resolve()
        actual = digest(path)
        require(actual == entry["sha256"], f"input hash mismatch: {path}")
        hashes[str(path)] = actual
        return path

    roles = read_roles([checked(e) for e in config["role_manifests"]])
    genome_path = checked(config["genome"])
    genome = load_genome(genome_path)
    additions_path = checked(config["additions"])
    additions = []
    for row in json.loads(additions_path.read_text()):
        row["introns"] = tuple(tuple(v) for v in row["introns"])
        row["novel_introns"] = tuple(tuple(v) for v in row["novel_introns"])
        additions.append(Addition(**row))
    require(additions, "no frozen additions/controls")
    require(len({a.addition_id for a in additions}) == len(additions), "duplicate addition/control ID")
    purpose = config.get("purpose")
    require(purpose in ("synthetic", "b1", "c0_diagnostic", "c2_training"), "explicit purpose required")
    pcr_linkage = config.get("pcr_linkage", "strict_clique")
    require(pcr_linkage in PCR_LINKAGE_MODES, f"unknown pcr_linkage: {pcr_linkage}")

    ref_binding = a4_attestation = p4_info = p5_info = None
    if purpose == "b1":
        gate = json.loads(checked(config.get("qc_gate")).read_text())
        a4_attestation = verify_a4_attestations(gate, additions)
        ref_binding = verify_reference_binding(config, genome, genome_path, additions)
        p4_info = verify_p4_controls(additions, config, checked)
        p5_info = verify_p5_decoys(additions, genome)

    completeness_data = None
    completeness_pop = config.get("completeness_population", "score" if purpose == "b1" else "train_track")
    if purpose == "b1":
        require(completeness_pop == "score",
                f"B1 scoring requires completeness_population='score', got {completeness_pop!r}")
    if purpose == "c2_training":
        require_training_eligible("c2_training_eligible", population=completeness_pop)
    if config.get("completeness") is not None:
        comp_path = checked(config["completeness"])
        completeness_data = load_completeness_codes(comp_path, population=completeness_pop)
    elif purpose == "b1":
        raise EvidenceError("B1 scoring requires a hashed C0 completeness input (completeness)")

    specs, observations, qc = [], [], []
    metadata_by_run = {}
    seen = set()
    with tempfile.TemporaryDirectory(prefix="evidence_idx_") as tmpdir:
        with DiskReadIndex(Path(tmpdir) / "read_index.sqlite") as disk_index:
            for original in config["runs"]:
                spec = dict(original)
                key = (spec["dataset"], spec["run"])
                require(key in roles, f"missing dataset role: {key}")
                role = roles[key]
                require(role["role"] != "excluded", f"excluded run requested: {key}")
                if purpose == "b1":
                    require(role["role"] == "b1_validation_only", f"not validation-only: {key}")
                elif purpose == "c2_training":
                    require_training_eligible(role)
                require(role["species"] == spec["species"], f"manifest species mismatch: {key}")
                require(spec["source"] in SOURCES, f"unknown source: {key}")
                require(spec["assembly"] == config["assembly"], f"assembly mismatch: {key}")
                require(type(spec["uf"]) is bool, f"uf must be an explicit boolean: {key}")
                require(spec["annotation_independence"] in ("independent", "historically used by the reference", "unknown"),
                        f"missing annotation independence: {key}")
                require(type(spec["model_independent"]) is bool, f"missing model independence: {key}")
                spec.setdefault("arm", "primary")
                require(spec["arm"] in ("primary", "min121"), f"invalid arm: {key}")
                armkey = key + (spec["arm"],)
                require(armkey not in seen, f"duplicate run/arm: {armkey}")
                seen.add(armkey)
                if spec.get("status") != "complete":
                    raise EvidenceError(f"missing/incomplete run: {key}, status={spec.get('status', 'missing')}")
                spec["alignment"] = str(checked(spec["alignment"]))
                if purpose != "synthetic":
                    done_path = checked(spec["done"])
                    checked(spec["provenance"])
                    done = dict(line.split("=", 1) for line in done_path.read_text().splitlines() if "=" in line)
                    require(done.get("bam_md5") == digest(spec["alignment"], "md5"), f"DONE BAM hash mismatch: {key}")
                    if spec["source"] == "ONT":
                        audit = json.loads(checked(spec.get("orientation_audit")).read_text())
                        require(done.get("uf") == ("-uf" if spec["uf"] else "none"), f"DONE uf mismatch: {key}")
                        require(audit.get("status") == done.get("audit_status"), f"audit/DONE disagreement: {key}")
                        require(spec["uf"] == (audit.get("status") == "PASS"), f"uf/audit disagreement: {key}")
                        if spec["uf"]:
                            require(audit.get("sense_read_fraction", 0) >= .95, f"A39 orientation gate failed: {key}")
                meta_path = checked(spec["metadata"])
                meta = json.loads(meta_path.read_text())
                metadata_by_run[(key[0], key[1], spec["arm"])] = meta
                got, stats = load_run(spec, meta, genome, role, samtools, index=disk_index)
                if purpose == "c2_training":
                    for o in got:
                        require_training_eligible(role, o.metadata)
                observations.extend(got)
                stats.update(dataset=key[0], run=key[1], species=spec["species"], source=spec["source"],
                             arm=spec["arm"], annotation_independence=spec["annotation_independence"],
                             model_independent=spec["model_independent"], uf=spec["uf"])
                qc.append(stats)
                specs.append(spec)
            require(specs, "no runs declared")
            for spec in specs:
                if spec["source"] in ("EST", "FL-cDNA"):
                    key = (spec["dataset"], spec["run"])
                    require(all(key + (arm,) in seen for arm in ("primary", "min121")),
                            f"A37 missing paired EST arm: {key}")
            require(all(a.assembly == config["assembly"] for a in additions), "addition assembly mismatch")
            require(all(any(s["species"] == a.species for s in specs) for a in additions),
                    "species has additions but no declared evidence runs")
            reconciliation = None
            if purpose == "b1" or config.get("reconcile_manifest"):
                reconciliation = reconcile_manifest(roles, specs, additions, config)
            attach_completeness_codes(observations, completeness_data, require_all=(purpose == "b1"))
            diagnostic = pcr_diagnostics(observations, additions, specs)
            refusal = ("A16 non-transitive 10-nt PCR equivalence"
                       if diagnostic["non_clique_groups"] and pcr_linkage == "strict_clique" else None)
            if refusal:
                # Preserve pre-scoring diagnostics on a scientific stop, with no scores or DONE.
                output.mkdir(parents=True)
                write_csv(output / "PCR_diagnostic_runs.csv", diagnostic["per_run"])
                write_csv(output / "PCR_diagnostic_additions.csv", diagnostic["per_addition"])
                report = dict(status="scoring_refused", reason=refusal, purpose=purpose,
                              inputs_sha256=hashes, pcr_diagnostic=diagnostic,
                              pcr_linkage=pcr_linkage,
                              chain_readings=CHAIN_READINGS, chain_reading_decision=CHAIN_DECISION,
                              incomplete_work=INCOMPLETE_WORK,
                              outputs_sha256={p.name: digest(p) for p in sorted(output.iterdir())})
                (output / "PROVENANCE.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
                raise RuleUnresolved(refusal)
            observations = assign_molecules(observations, pcr_linkage=pcr_linkage)
            disk_index.insert_observations(observations, replace=True)
            # Controls are scored before additions (§10); the PCR diagnostic above is unscored.
            controls = [a for a in additions if a.control != "addition"]
            rows = score_scopes(controls, disk_index, specs)
            rows.extend(score_scopes([a for a in additions if a.control == "addition"], disk_index, specs))
            tables = table_inputs(rows)
            a37_bins = a37_length_bin_tables(rows)
            s12d_rows = s12d_completeness_table(
                observations, qc, cluster_counts=completeness_data["cluster_counts"] if completeness_data else None)
            p2_rows = p2_summary_table(additions, config, checked) if (purpose == "b1" or "p2_reference_alternatives" in config) else []
            a7_rows = score_a7_sensitivities(
                additions, specs, metadata_by_run, genome, roles, samtools, index=disk_index, pcr_linkage=pcr_linkage
            ) if (purpose == "b1" or config.get("run_a7_sensitivity")) else []
            # Commit output only after every run and every rule gate passes. Failed runs
            # leave no seemingly complete table with a smaller denominator.
            output.mkdir(parents=True)
            write_csv(output / "per_addition.csv", rows)
            write_csv(output / "S12_inputs.csv", tables)
            write_csv(output / "S12c_runs.csv", qc)
            write_csv(output / "A37_length_bins.csv", a37_bins)
            if s12d_rows:
                write_csv(output / "S12d_completeness.csv", s12d_rows)
            if p2_rows:
                write_csv(output / "P2_summary.csv", p2_rows)
            if a7_rows:
                write_csv(output / "A7_sensitivity.csv", a7_rows)
            write_csv(output / "PCR_diagnostic_runs.csv", diagnostic["per_run"])
            write_csv(output / "PCR_diagnostic_additions.csv", diagnostic["per_addition"])
            with open(output / "C0_observations.jsonl", "w") as f:
                for o in observations:
                    f.write(json.dumps(asdict(o), sort_keys=True) + "\n")
            missing_outputs = []
            if not s12d_rows:
                missing_outputs.append("S12d_completeness.csv omitted (no C0 completeness input provided)")
            if not p2_rows:
                missing_outputs.append("P2_summary.csv omitted (not requested for this purpose)")
            if not a7_rows:
                missing_outputs.append("A7_sensitivity.csv omitted (not requested for this purpose)")
            report = {
                "schema": config["schema"], "purpose": purpose, "inputs_sha256": hashes,
                "source_thresholds": THRESHOLDS,
                "chain_readings": CHAIN_READINGS,
                "chain_reading_decision": CHAIN_DECISION,
                "pcr_linkage": pcr_linkage,
                "read_index_backend": "sqlite3",
                "pcr_diagnostic": diagnostic,
                "incomplete_work": INCOMPLETE_WORK,
                "manifest_reconciliation": reconciliation,
                "reference_binding": ref_binding,
                "a4_attestation": a4_attestation,
                "p4_controls": p4_info,
                "p5_decoys": p5_info,
                "missing_outputs": missing_outputs,
                "outputs_sha256": {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()},
            }
            (output / "PROVENANCE.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
            (output / "DONE").write_text("provenance_sha256=" + digest(output / "PROVENANCE.json") + "\n")


if __name__ == "__main__":
    sys.exit(main())
