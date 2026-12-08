#!/usr/bin/env python3
"""Deterministic B73-only FLNC read selector for Wang et al. (2020) Zenodo 2611319.

Implements Protocol B1 §3.1, §A7-P, and §A18.8 (issue #7):
- Parses ``F1maize.FINAL.demux_FL_count.txt``, ``F1maize.FINAL.gff``, optional
  Cupcake ``read_stat.txt`` / barcode / sample maps, and FLNC FASTA/FASTQ reads.
- Fails closed on hybrid (F1), non-B73 (e.g. Mo17, Ki11), ambiguous/shared,
  zero-count, or unmatched reads so only unambiguously B73-specific FLNC reads
  enter the primary B73-direct FASTA.
- Emits a B73-only primary FASTA, a retained all-record stratified TSV (and
  optional pooled stratified FASTA / B73-only GFF), and a SHA-256 provenance
  JSON summary.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Iterable

STRATUM_B73_ONLY = "b73_only"
STRATUM_NON_B73 = "non_b73"
STRATUM_HYBRID = "hybrid"
STRATUM_AMBIGUOUS = "ambiguous"
STRATUM_ZERO_COUNT = "zero_count"
STRATUM_UNMATCHED = "unmatched"

ALL_STRATA = (
    STRATUM_B73_ONLY,
    STRATUM_NON_B73,
    STRATUM_HYBRID,
    STRATUM_AMBIGUOUS,
    STRATUM_ZERO_COUNT,
    STRATUM_UNMATCHED,
)

ALLOWED_SAMPLE_GROUPS = ("b73", "non_b73", "hybrid", "unknown")

_HYBRID_MARKERS = re.compile(
    r"(?:b73x|xb73|mo17x|xmo17|ki11x|xki11|(?:^|[_\-.|/])x(?:[_\-.|/]|$)|"
    r"(?:^|[_\-.|/])f1(?:[_\-.|/]|$)|hybrid|pooled?|mixed|bxk|kxb|bxm|mxb)",
    re.IGNORECASE,
)
_NON_B73_INBREDS = re.compile(
    r"(?:^|[^a-z0-9])(mo17|ki11|w22|oh43|cml\d+|ph207)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_B73_TOKEN = re.compile(
    r"(?:^|[^a-z0-9])b73(?:(?:rep)?\d+|[^a-z0-9]|$)",
    re.IGNORECASE,
)
_AMBIG_MARKERS = re.compile(r"(?:^|[^a-z0-9])(unknown|ambig(?:uous)?|unassigned)(?:[^a-z0-9]|$)", re.IGNORECASE)
_MOVIE_RE = re.compile(r"^(m\d{4,}_[0-9]{6}_[0-9]{6}(?:_s\d+_p\d+)?)")
_PB_ID_RE = re.compile(r"\b(PB\.\d+\.\d+)\b")


@dataclass(frozen=True)
class DemuxRow:
    """Parsed row from ``demux_FL_count.txt`` with per-genotype FL counts."""

    record_id: str
    b73_count: int
    non_b73_count: int
    hybrid_count: int
    unknown_count: int
    stratum: str
    b73_samples: tuple[str, ...]
    non_empty_samples: tuple[str, ...]


@dataclass(frozen=True)
class DemuxTable:
    """Full parsed ``demux_FL_count.txt`` table and column classification."""

    sample_columns: dict[str, str]
    rows: dict[str, DemuxRow]
    counts_by_stratum: dict[str, int]
    fl_counts_by_group: dict[str, int]


@dataclass(frozen=True)
class GffSummary:
    """Parsed isoform and optional read-membership summary from ``F1maize.FINAL.gff``."""

    transcripts: dict[str, dict]
    genes: set[str]
    exon_count: int
    read_to_isoforms: dict[str, set[str]]
    lines_by_transcript: dict[str, list[str]]
    header_lines: list[str]


@dataclass(frozen=True)
class ReadDecision:
    """Deterministic genotype stratum verdict for a single FLNC read."""

    read_id: str
    stratum: str
    selected_b73: bool
    source_sample: str
    isoform_id: str
    b73_fl_count: int
    non_b73_fl_count: int
    hybrid_fl_count: int
    unknown_fl_count: int
    reason: str


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of ``path`` in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_text_auto(path: Path):
    """Open plain text or gzip-compressed file (by magic bytes or ``.gz`` suffix)."""
    with path.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b" or path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="strict")
    return path.open("rt", encoding="utf-8", errors="strict")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` atomically via a temporary file in ``path.parent``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_open_output(path: Path):
    """Create a temp file in ``path.parent`` (gzip if ``.gz``) and return ``(tmp_path, handle)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        if path.suffix.lower() == ".gz":
            raw_fh = os.fdopen(fd, "wb")
            gz_fh = gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0)
            return tmp_path, gz_fh, raw_fh
        txt_fh = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        return tmp_path, txt_fh, None
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def classify_sample_column(name: str, sample_map: dict[str, str] | None = None) -> str:
    """Classify a sample/genotype label into ``b73``, ``non_b73``, ``hybrid``, or ``unknown``."""
    col = name.strip()
    if not col:
        return "unknown"

    if sample_map:
        mapped = sample_map.get(col)
        if mapped is None:
            lowered = {k.lower(): v for k, v in sample_map.items()}
            mapped = lowered.get(col.lower())
        if mapped is not None:
            norm = mapped.strip().lower()
            if norm in ALLOWED_SAMPLE_GROUPS:
                return norm
            # Allow mapped target to be a genotype/sample name like "B73" or "Mo17"
            col = mapped.strip()

    has_b73 = bool(_B73_TOKEN.search(col))
    has_non_b73 = bool(_NON_B73_INBREDS.search(col))
    has_hybrid = bool(_HYBRID_MARKERS.search(col))
    has_ambig = bool(_AMBIG_MARKERS.search(col))

    if has_ambig:
        return "unknown"
    if has_hybrid or (has_b73 and has_non_b73):
        return "hybrid"
    if has_non_b73:
        return "non_b73"
    if has_b73:
        return "b73"
    return "unknown"


def _row_stratum_from_counts(b73: int, non_b73: int, hybrid: int, unknown: int) -> str:
    other = non_b73 + hybrid + unknown
    if b73 > 0 and other == 0:
        return STRATUM_B73_ONLY
    if b73 == 0 and non_b73 > 0 and hybrid == 0 and unknown == 0:
        return STRATUM_NON_B73
    if b73 == 0 and hybrid > 0 and non_b73 == 0 and unknown == 0:
        return STRATUM_HYBRID
    if b73 == 0 and other == 0:
        return STRATUM_ZERO_COUNT
    return STRATUM_AMBIGUOUS


def parse_key_value_map(path: Path) -> dict[str, str]:
    """Parse a JSON object or 2-column TSV/CSV mapping file into ``dict[str, str]``."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Empty mapping file: {path}")
    if raw.startswith("{"):
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError(f"Mapping JSON must be an object: {path}")
        return {str(k).strip(): str(v).strip() for k, v in obj.items()}

    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    delim = "\t" if "\t" in lines[0] else ","
    out: dict[str, str] = {}
    for idx, line in enumerate(lines):
        parts = [p.strip() for p in next(csv.reader([line], delimiter=delim))]
        if len(parts) < 2:
            raise ValueError(f"{path}:{idx + 1}: expected at least 2 columns")
        if idx == 0 and parts[0].lower() in ("sample", "barcode", "primer", "movie", "key", "id"):
            continue
        out[parts[0]] = parts[1]
    return out


def parse_demux_counts(
    path: Path,
    sample_map: dict[str, str] | None = None,
) -> DemuxTable:
    """Parse ``F1maize.FINAL.demux_FL_count.txt`` (CSV or TSV) and classify every row."""
    with _open_text_auto(path) as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"Demux count file is empty: {path}")

    header_line = lines[0]
    delim = "\t" if "\t" in header_line else ","
    reader = csv.reader(lines, delimiter=delim)
    header = [c.strip() for c in next(reader)]
    if len(header) < 2:
        raise ValueError(f"{path}: expected ID column plus >= 1 sample columns, got {header!r}")

    id_aliases = {"id", "pbid", "isoform_id", "transcript_id", "read_id"}
    id_idx = None
    for idx, col in enumerate(header):
        if col.lower() in id_aliases:
            id_idx = idx
            break
    if id_idx is None:
        raise ValueError(f"{path}: no ID column ({sorted(id_aliases)}) found in header {header!r}")

    sample_cols: dict[str, str] = {}
    col_indices: list[tuple[int, str, str]] = []
    seen_cols: set[str] = set()
    for idx, col in enumerate(header):
        if idx == id_idx:
            continue
        if not col or col in seen_cols:
            raise ValueError(f"{path}: empty or duplicate sample column {col!r}")
        seen_cols.add(col)
        group = classify_sample_column(col, sample_map)
        sample_cols[col] = group
        col_indices.append((idx, col, group))

    rows: dict[str, DemuxRow] = {}
    counts_by_stratum = {
        STRATUM_B73_ONLY: 0,
        STRATUM_NON_B73: 0,
        STRATUM_HYBRID: 0,
        STRATUM_AMBIGUOUS: 0,
        STRATUM_ZERO_COUNT: 0,
    }
    fl_counts_by_group = {g: 0 for g in ALLOWED_SAMPLE_GROUPS}

    for row_num, cells in enumerate(reader, start=2):
        if len(cells) != len(header):
            raise ValueError(f"{path}:{row_num}: expected {len(header)} columns, got {len(cells)}")
        rec_id = cells[id_idx].strip()
        if not rec_id:
            raise ValueError(f"{path}:{row_num}: empty record ID")
        if rec_id in rows:
            raise ValueError(f"{path}:{row_num}: duplicate record ID {rec_id!r}")

        totals = {g: 0 for g in ALLOWED_SAMPLE_GROUPS}
        b73_samples: list[str] = []
        non_empty_samples: list[str] = []
        for idx, col, group in col_indices:
            raw_val = cells[idx].strip()
            try:
                val = int(raw_val)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{row_num}: non-integer count {raw_val!r} in column {col!r}"
                ) from exc
            if val < 0:
                raise ValueError(f"{path}:{row_num}: negative count {val} in column {col!r}")
            totals[group] += val
            fl_counts_by_group[group] += val
            if val > 0:
                non_empty_samples.append(col)
                if group == "b73":
                    b73_samples.append(col)

        stratum = _row_stratum_from_counts(
            totals["b73"], totals["non_b73"], totals["hybrid"], totals["unknown"]
        )
        counts_by_stratum[stratum] += 1
        rows[rec_id] = DemuxRow(
            record_id=rec_id,
            b73_count=totals["b73"],
            non_b73_count=totals["non_b73"],
            hybrid_count=totals["hybrid"],
            unknown_count=totals["unknown"],
            stratum=stratum,
            b73_samples=tuple(b73_samples),
            non_empty_samples=tuple(non_empty_samples),
        )

    return DemuxTable(
        sample_columns=sample_cols,
        rows=rows,
        counts_by_stratum=counts_by_stratum,
        fl_counts_by_group=fl_counts_by_group,
    )


def _parse_gff_attributes(attr_field: str) -> dict[str, str]:
    """Parse both GFF3 (``key=val;``) and GTF (``key "val";``) attributes."""
    attrs: dict[str, str] = {}
    for raw_item in attr_field.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            attrs[k.strip()] = v.strip().strip('"')
        else:
            parts = item.split(None, 1)
            if len(parts) == 2:
                attrs[parts[0].strip()] = parts[1].strip().strip('"')
    return attrs


def parse_gff_isoforms(path: Path) -> GffSummary:
    """Parse ``F1maize.FINAL.gff`` (GTF or GFF3) into transcript metadata and optional read links."""
    transcripts: dict[str, dict] = {}
    genes: set[str] = set()
    exon_count = 0
    read_to_isoforms: dict[str, set[str]] = {}
    lines_by_transcript: dict[str, list[str]] = {}
    header_lines: list[str] = []

    with _open_text_auto(path) as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#"):
                header_lines.append(line)
                continue
            cols = line.split("\t")
            if len(cols) != 9:
                raise ValueError(f"{path}:{line_num}: expected 9 GFF/GTF columns, got {len(cols)}")
            chrom, _src, ftype, start_s, end_s, _score, strand, _phase, attr_s = cols
            try:
                start = int(start_s)
                end = int(end_s)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_num}: invalid coordinates {start_s!r}..{end_s!r}") from exc

            attrs = _parse_gff_attributes(attr_s)
            ftype_l = ftype.lower()
            tx_raw = attrs.get("transcript_id") or (
                attrs.get("ID") if ftype_l in ("transcript", "mrna") else attrs.get("Parent")
            )
            gene_id = attrs.get("gene_id") or (
                attrs.get("ID") if ftype_l == "gene" else attrs.get("Parent")
            )
            if gene_id:
                for gid in gene_id.split(","):
                    if gid.strip():
                        genes.add(gid.strip())
            if ftype_l == "exon":
                exon_count += 1
            if not tx_raw:
                continue

            for tx_id in (t.strip() for t in tx_raw.split(",") if t.strip()):
                info = transcripts.setdefault(
                    tx_id,
                    {
                        "gene_id": gene_id or "",
                        "chrom": chrom,
                        "strand": strand,
                        "start": start,
                        "end": end,
                        "exon_count": 0,
                        "read_ids": set(),
                        "sample": None,
                        "genotype": None,
                        "genotype_tags": [],
                    },
                )
                info["start"] = min(info["start"], start)
                info["end"] = max(info["end"], end)
                if ftype_l == "exon":
                    info["exon_count"] += 1
                for rk in ("reads", "read_ids", "flnc", "members", "member_reads"):
                    if rk in attrs and attrs[rk]:
                        for rid in re.split(r"[,;\s]+", attrs[rk].strip()):
                            if rid:
                                info["read_ids"].add(rid)
                                read_to_isoforms.setdefault(rid, set()).add(tx_id)
                if "sample" in attrs and attrs["sample"]:
                    info["sample"] = attrs["sample"]
                    if attrs["sample"] not in info["genotype_tags"]:
                        info["genotype_tags"].append(attrs["sample"])
                if "genotype" in attrs and attrs["genotype"]:
                    info["genotype"] = attrs["genotype"]
                    if attrs["genotype"] not in info["genotype_tags"]:
                        info["genotype_tags"].append(attrs["genotype"])
                lines_by_transcript.setdefault(tx_id, []).append(line)

    return GffSummary(
        transcripts=transcripts,
        genes=genes,
        exon_count=exon_count,
        read_to_isoforms=read_to_isoforms,
        lines_by_transcript=lines_by_transcript,
        header_lines=header_lines,
    )


def parse_read_stat(path: Path) -> dict[str, set[str]]:
    """Parse Cupcake ``read_stat.txt`` mapping read IDs to collapsed isoform IDs."""
    with _open_text_auto(path) as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"Empty read_stat file: {path}")
    delim = "\t" if "\t" in lines[0] else ","
    reader = csv.reader(lines, delimiter=delim)
    header = [c.strip() for c in next(reader)]
    lower = [c.lower() for c in header]

    read_col = next((i for i, c in enumerate(lower) if c in ("id", "read_id", "flnc_id")), None)
    iso_col = next((i for i, c in enumerate(lower) if c in ("pbid", "isoform_id", "transcript_id")), None)
    if read_col is None or iso_col is None:
        raise ValueError(f"{path}: expected read ID and pbid columns, got {header!r}")

    mapping: dict[str, set[str]] = {}
    for row_num, cells in enumerate(reader, start=2):
        if len(cells) <= max(read_col, iso_col):
            raise ValueError(f"{path}:{row_num}: truncated row")
        rid = cells[read_col].strip()
        pbid = cells[iso_col].strip()
        if not rid or not pbid:
            raise ValueError(f"{path}:{row_num}: empty read ID or isoform ID")
        mapping.setdefault(rid, set()).add(pbid)
    return mapping


def iter_flnc_records(path: Path) -> Iterable[tuple[str, str]]:
    """Stream ``(header, sequence)`` pairs from FASTA or FASTQ (plain or gzipped)."""
    with _open_text_auto(path) as fh:
        first = ""
        for raw in fh:
            if raw.strip():
                first = raw.rstrip("\r\n")
                break
        if not first:
            raise ValueError(f"FLNC sequence file is empty: {path}")

        if first.startswith(">"):
            header = first[1:].strip()
            if not header:
                raise ValueError(f"{path}: empty FASTA header")
            seq_parts: list[str] = []
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    seq = "".join(seq_parts)
                    if not seq:
                        raise ValueError(f"{path}: empty sequence for {header!r}")
                    yield header, seq
                    header = line[1:].strip()
                    if not header:
                        raise ValueError(f"{path}: empty FASTA header")
                    seq_parts = []
                else:
                    seq_parts.append(line)
            seq = "".join(seq_parts)
            if not seq:
                raise ValueError(f"{path}: empty sequence for {header!r}")
            yield header, seq
        elif first.startswith("@"):
            def _next_fastq(h_line: str):
                seq_line = fh.readline()
                plus_line = fh.readline()
                qual_line = fh.readline()
                if not seq_line or not plus_line or not qual_line:
                    raise ValueError(f"{path}: truncated FASTQ record near {h_line!r}")
                h = h_line[1:].strip()
                s = seq_line.strip()
                p = plus_line.strip()
                q = qual_line.strip()
                if not h or not s or not p.startswith("+") or len(s) != len(q):
                    raise ValueError(f"{path}: malformed FASTQ record {h!r}")
                return h, s

            yield _next_fastq(first)
            for raw in fh:
                if not raw.strip():
                    continue
                if not raw.startswith("@"):
                    raise ValueError(f"{path}: expected '@' FASTQ header, got {raw!r}")
                yield _next_fastq(raw.rstrip("\r\n"))
        else:
            raise ValueError(f"{path}: unrecognized FASTA/FASTQ header line {first!r}")


def _add_unique_hint(target: list[str], value: str) -> None:
    if value and value not in target:
        target.append(value)


def extract_header_metadata(
    header: str,
    demux: DemuxTable,
    barcode_map: dict[str, str] | None = None,
    sample_map: dict[str, str] | None = None,
) -> dict[str, str | None]:
    """Extract read_id, optional isoform ID, and sample/genotype clues from an FLNC header."""
    tokens = header.strip().split()
    raw_id = tokens[0]
    read_id = raw_id
    kv: dict[str, str] = {}
    kv_items: list[tuple[str, str]] = []

    for part in re.split(r"[\s;]+", header.strip()):
        if "=" in part:
            k, v = part.split("=", 1)
            kl, vs = k.strip().lower(), v.strip()
            kv[kl] = vs
            kv_items.append((kl, vs))

    pbid = kv.get("pbid") or kv.get("transcript_id") or kv.get("isoform") or kv.get("isoform_id")
    if pbid is None and "|" in raw_id:
        for piece in raw_id.split("|"):
            if _PB_ID_RE.fullmatch(piece):
                pbid = piece
                break
    if pbid is None:
        m_pb = _PB_ID_RE.search(header)
        if m_pb:
            pbid = m_pb.group(1)

    hints: list[str] = []
    fallback_hints: list[str] = []
    for k, v in kv_items:
        if not v:
            continue
        if k in ("sample", "genotype", "cultivar", "stratum"):
            _add_unique_hint(hints, v)
        elif k in ("barcode", "primer", "bc"):
            resolved = barcode_map.get(v, v) if barcode_map else v
            if (
                (barcode_map and v in barcode_map)
                or resolved in demux.sample_columns
                or classify_sample_column(resolved, sample_map) != "unknown"
            ):
                _add_unique_hint(hints, resolved)
            else:
                _add_unique_hint(fallback_hints, resolved)

    if "|" in raw_id:
        for piece in raw_id.split("|"):
            if (
                piece in demux.sample_columns
                or classify_sample_column(piece, sample_map) != "unknown"
                or piece.lower() in ("unknown", "ambiguous", "ambig", "unassigned")
            ):
                _add_unique_hint(hints, piece)

    if barcode_map:
        m_mov = _MOVIE_RE.match(raw_id)
        if m_mov and m_mov.group(1) in barcode_map:
            _add_unique_hint(hints, barcode_map[m_mov.group(1)])

    if not hints and fallback_hints:
        hints = fallback_hints

    if hints:
        groups = {classify_sample_column(h, sample_map) for h in hints}
        if len(groups) > 1:
            header_group: str | None = "conflict"
            sample_hint: str | None = ",".join(hints)
        else:
            header_group = next(iter(groups))
            sample_hint = hints[0] if len(hints) == 1 else ",".join(hints)
    else:
        header_group = None
        sample_hint = None

    return {
        "read_id": read_id,
        "pbid": pbid,
        "sample_hint": sample_hint,
        "header_group": header_group,
    }


def _find_gff_genotype_conflict(
    candidate_pbids: list[str],
    gff: GffSummary | None,
    sample_map: dict[str, str] | None,
) -> str | None:
    """Return conflicting non-B73 GFF genotype/sample tag on any candidate isoform, else None."""
    if gff is None:
        return None
    for pid in candidate_pbids:
        ginfo = gff.transcripts.get(pid)
        if not ginfo:
            continue
        tags = list(ginfo.get("genotype_tags") or ())
        for key in ("genotype", "sample"):
            val = ginfo.get(key)
            if val and val not in tags:
                tags.append(val)
        for gtag in tags:
            if classify_sample_column(gtag, sample_map) != "b73":
                return gtag
    return None


def classify_flnc_read(
    read_id: str,
    header: str,
    demux: DemuxTable,
    gff: GffSummary | None = None,
    read_to_isoforms: dict[str, set[str]] | None = None,
    barcode_map: dict[str, str] | None = None,
    sample_map: dict[str, str] | None = None,
) -> ReadDecision:
    """Deterministically assign one FLNC read to its genotype stratum (fail-closed)."""
    meta = extract_header_metadata(header, demux, barcode_map=barcode_map, sample_map=sample_map)
    candidate_pbids: list[str] = []
    seen_pbids: set[str] = set()

    for src_set in (
        read_to_isoforms.get(read_id, set()) if read_to_isoforms else set(),
        gff.read_to_isoforms.get(read_id, set()) if gff else set(),
        {meta["pbid"]} if meta["pbid"] else set(),
        {read_id} if read_id in demux.rows else set(),
    ):
        for pid in sorted(src_set):
            if pid and pid not in seen_pbids:
                seen_pbids.add(pid)
                candidate_pbids.append(pid)

    header_hint = meta["sample_hint"]
    header_group = meta.get("header_group") or (
        classify_sample_column(header_hint, sample_map) if header_hint else None
    )

    if candidate_pbids:
        matched_rows = [demux.rows[pid] for pid in candidate_pbids if pid in demux.rows]
        missing_pbids = [pid for pid in candidate_pbids if pid not in demux.rows]
        iso_label = ",".join(candidate_pbids)

        if not matched_rows:
            if header_group == "conflict":
                return ReadDecision(
                    read_id, STRATUM_AMBIGUOUS, False, header_hint or "", iso_label,
                    0, 0, 0, 0, "conflicting_header_genotypes"
                )
            if header_group == "b73":
                conflict_tag = _find_gff_genotype_conflict(candidate_pbids, gff, sample_map)
                if conflict_tag is not None:
                    return ReadDecision(
                        read_id, STRATUM_AMBIGUOUS, False, conflict_tag, iso_label,
                        0, 0, 0, 0, "gff_genotype_conflict"
                    )
                return ReadDecision(
                    read_id, STRATUM_B73_ONLY, True, header_hint or "B73", iso_label,
                    0, 0, 0, 0, "header_b73_isoform_not_in_demux"
                )
            if header_group == "non_b73":
                return ReadDecision(
                    read_id, STRATUM_NON_B73, False, header_hint or "", iso_label,
                    0, 0, 0, 0, "header_non_b73_isoform_not_in_demux"
                )
            if header_group == "hybrid":
                return ReadDecision(
                    read_id, STRATUM_HYBRID, False, header_hint or "", iso_label,
                    0, 0, 0, 0, "header_hybrid_isoform_not_in_demux"
                )
            return ReadDecision(
                read_id, STRATUM_UNMATCHED, False, header_hint or "", iso_label,
                0, 0, 0, 0, "isoform_missing_from_demux"
            )

        b73_tot = sum(r.b73_count for r in matched_rows)
        non_b73_tot = sum(r.non_b73_count for r in matched_rows)
        hybrid_tot = sum(r.hybrid_count for r in matched_rows)
        unknown_tot = sum(r.unknown_count for r in matched_rows)
        strata = {r.stratum for r in matched_rows}

        if missing_pbids or len(strata) > 1 or STRATUM_AMBIGUOUS in strata:
            return ReadDecision(
                read_id, STRATUM_AMBIGUOUS, False, header_hint or "", iso_label,
                b73_tot, non_b73_tot, hybrid_tot, unknown_tot, "conflicting_or_ambiguous_isoforms"
            )

        iso_stratum = next(iter(strata))
        # Cross-check optional GFF isoform genotype tag if present
        if iso_stratum == STRATUM_B73_ONLY:
            conflict_tag = _find_gff_genotype_conflict(candidate_pbids, gff, sample_map)
            if conflict_tag is not None:
                return ReadDecision(
                    read_id, STRATUM_AMBIGUOUS, False, conflict_tag, iso_label,
                    b73_tot, non_b73_tot, hybrid_tot, unknown_tot, "gff_genotype_conflict"
                )

        b73_samples = sorted({s for r in matched_rows for s in r.b73_samples})
        all_samples = sorted({s for r in matched_rows for s in r.non_empty_samples})
        source_sample = header_hint or (",".join(b73_samples) if iso_stratum == STRATUM_B73_ONLY else ",".join(all_samples))

        if header_group is not None:
            if header_group == "conflict":
                return ReadDecision(
                    read_id, STRATUM_AMBIGUOUS, False, header_hint or source_sample, iso_label,
                    b73_tot, non_b73_tot, hybrid_tot, unknown_tot, "conflicting_header_genotypes"
                )
            if iso_stratum == STRATUM_B73_ONLY and header_group != "b73":
                return ReadDecision(
                    read_id, STRATUM_AMBIGUOUS, False, header_hint or source_sample, iso_label,
                    b73_tot, non_b73_tot, hybrid_tot, unknown_tot, "header_conflicts_with_b73_isoform"
                )
            if iso_stratum != STRATUM_B73_ONLY and header_group == "b73":
                return ReadDecision(
                    read_id, STRATUM_AMBIGUOUS, False, header_hint or source_sample, iso_label,
                    b73_tot, non_b73_tot, hybrid_tot, unknown_tot, "b73_header_on_non_b73_isoform"
                )

        if iso_stratum == STRATUM_B73_ONLY:
            return ReadDecision(
                read_id, STRATUM_B73_ONLY, True, source_sample, iso_label,
                b73_tot, non_b73_tot, hybrid_tot, unknown_tot, "demux_b73_only"
            )
        return ReadDecision(
            read_id, iso_stratum, False, source_sample, iso_label,
            b73_tot, non_b73_tot, hybrid_tot, unknown_tot, f"demux_{iso_stratum}"
        )

    # Header-only fallback when no isoform link exists
    if header_group == "conflict":
        return ReadDecision(
            read_id, STRATUM_AMBIGUOUS, False, header_hint or "", "",
            0, 0, 0, 0, "conflicting_header_genotypes"
        )
    if header_group == "b73":
        return ReadDecision(
            read_id, STRATUM_B73_ONLY, True, header_hint or "B73", "",
            0, 0, 0, 0, "header_b73_only"
        )
    if header_group == "non_b73":
        return ReadDecision(
            read_id, STRATUM_NON_B73, False, header_hint or "", "",
            0, 0, 0, 0, "header_non_b73"
        )
    if header_group == "hybrid":
        return ReadDecision(
            read_id, STRATUM_HYBRID, False, header_hint or "", "",
            0, 0, 0, 0, "header_hybrid"
        )
    if header_group == "unknown":
        return ReadDecision(
            read_id, STRATUM_AMBIGUOUS, False, header_hint or "", "",
            0, 0, 0, 0, "header_unknown_sample"
        )

    return ReadDecision(
        read_id, STRATUM_UNMATCHED, False, "", "",
        0, 0, 0, 0, "unmatched_read"
    )


def select_wang2020_b73_flnc(
    flnc_path: Path,
    demux_path: Path,
    out_b73_path: Path,
    out_stratified_path: Path,
    out_provenance_path: Path,
    gff_path: Path | None = None,
    read_stat_path: Path | None = None,
    sample_map_path: Path | None = None,
    barcode_map_path: Path | None = None,
    out_pooled_path: Path | None = None,
    out_b73_gff_path: Path | None = None,
    command: list[str] | None = None,
) -> dict:
    """Run deterministic B73-only Wang 2020 FLNC selection and write outputs + provenance JSON."""
    if out_b73_gff_path is not None and gff_path is None:
        raise ValueError("--out-b73-gff requires --gff")
    sample_map = parse_key_value_map(sample_map_path) if sample_map_path else None
    barcode_map = parse_key_value_map(barcode_map_path) if barcode_map_path else None
    demux = parse_demux_counts(demux_path, sample_map=sample_map)
    gff = parse_gff_isoforms(gff_path) if gff_path else None
    if out_b73_gff_path is not None and gff is None:
        raise ValueError("--out-b73-gff requires --gff")
    read_to_isoforms = parse_read_stat(read_stat_path) if read_stat_path else None

    b73_tmp, b73_fh, b73_raw = _atomic_open_output(out_b73_path)
    tsv_tmp, tsv_fh, _ = _atomic_open_output(out_stratified_path)
    pooled_tmp = pooled_fh = pooled_raw = None
    if out_pooled_path is not None:
        pooled_tmp, pooled_fh, pooled_raw = _atomic_open_output(out_pooled_path)

    counts_by_stratum = {s: 0 for s in ALL_STRATA}
    counts_by_reason: dict[str, int] = {}
    seen_reads: set[str] = set()
    total_reads = 0

    def _write_line(fh, is_binary: bool, text: str) -> None:
        fh.write(text.encode("utf-8") if is_binary else text)

    b73_is_gz = out_b73_path.suffix.lower() == ".gz"
    pooled_is_gz = out_pooled_path.suffix.lower() == ".gz" if out_pooled_path else False

    try:
        tsv_fh.write(
            "read_id\tstratum\tselected_b73\tsource_sample\tisoform_id\t"
            "b73_fl_count\tnon_b73_fl_count\thybrid_fl_count\tunknown_fl_count\treason\n"
        )
        for header, seq in iter_flnc_records(flnc_path):
            total_reads += 1
            read_id = header.split()[0]
            if read_id in seen_reads:
                raise ValueError(f"{flnc_path}: duplicate read ID {read_id!r}")
            seen_reads.add(read_id)

            dec = classify_flnc_read(
                read_id=read_id,
                header=header,
                demux=demux,
                gff=gff,
                read_to_isoforms=read_to_isoforms,
                barcode_map=barcode_map,
                sample_map=sample_map,
            )
            counts_by_stratum[dec.stratum] += 1
            counts_by_reason[dec.reason] = counts_by_reason.get(dec.reason, 0) + 1

            tsv_fh.write(
                f"{dec.read_id}\t{dec.stratum}\t{'true' if dec.selected_b73 else 'false'}\t"
                f"{dec.source_sample}\t{dec.isoform_id}\t"
                f"{dec.b73_fl_count}\t{dec.non_b73_fl_count}\t"
                f"{dec.hybrid_fl_count}\t{dec.unknown_fl_count}\t{dec.reason}\n"
            )
            if dec.selected_b73:
                _write_line(b73_fh, b73_is_gz, f">{header}\n{seq}\n")
            if pooled_fh is not None:
                _write_line(pooled_fh, pooled_is_gz, f">{header} stratum={dec.stratum}\n{seq}\n")

        b73_fh.close()
        if b73_raw is not None:
            b73_raw.close()
        tsv_fh.close()
        if pooled_fh is not None:
            pooled_fh.close()
        if pooled_raw is not None:
            pooled_raw.close()

        os.replace(b73_tmp, out_b73_path)
        os.replace(tsv_tmp, out_stratified_path)
        if pooled_tmp is not None and out_pooled_path is not None:
            os.replace(pooled_tmp, out_pooled_path)
    except Exception:
        for fh in (b73_fh, b73_raw, tsv_fh, pooled_fh, pooled_raw):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
        for tmp in (b73_tmp, tsv_tmp, pooled_tmp):
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        raise

    b73_gff_tx_count = 0
    if out_b73_gff_path is not None:
        if gff is None:
            raise ValueError("--out-b73-gff requires --gff")
        gff_lines = list(gff.header_lines)
        seen_gff_lines: set[str] = set()
        for tx_id, row in demux.rows.items():
            if row.stratum == STRATUM_B73_ONLY and tx_id in gff.lines_by_transcript:
                b73_gff_tx_count += 1
                for gl in gff.lines_by_transcript[tx_id]:
                    if gl not in seen_gff_lines:
                        seen_gff_lines.add(gl)
                        gff_lines.append(gl)
        _atomic_write_text(out_b73_gff_path, ("\n".join(gff_lines) + "\n") if gff_lines else "")

    gff_summary = None
    if gff is not None:
        gff_ids = set(gff.transcripts)
        demux_ids = set(demux.rows)
        gff_summary = {
            "total_transcripts": len(gff_ids),
            "total_genes": len(gff.genes),
            "total_exons": gff.exon_count,
            "matched_in_demux": len(gff_ids & demux_ids),
            "gff_only_isoforms": len(gff_ids - demux_ids),
            "demux_only_isoforms": len(demux_ids - gff_ids),
            "b73_only_isoforms": sum(
                1 for tid in (gff_ids & demux_ids) if demux.rows[tid].stratum == STRATUM_B73_ONLY
            ),
        }

    inputs_prov = {
        "flnc": {
            "path": str(flnc_path),
            "sha256": sha256_file(flnc_path),
            "size_bytes": flnc_path.stat().st_size,
        },
        "demux": {
            "path": str(demux_path),
            "sha256": sha256_file(demux_path),
            "size_bytes": demux_path.stat().st_size,
        },
    }
    for label, opt_path in (
        ("gff", gff_path),
        ("read_stat", read_stat_path),
        ("sample_map", sample_map_path),
        ("barcode_map", barcode_map_path),
    ):
        if opt_path is not None:
            inputs_prov[label] = {
                "path": str(opt_path),
                "sha256": sha256_file(opt_path),
                "size_bytes": opt_path.stat().st_size,
            }

    selected_b73 = counts_by_stratum[STRATUM_B73_ONLY]
    outputs_prov = {
        "b73_fasta": {
            "path": str(out_b73_path),
            "sha256": sha256_file(out_b73_path),
            "size_bytes": out_b73_path.stat().st_size,
            "record_count": selected_b73,
        },
        "stratified_tsv": {
            "path": str(out_stratified_path),
            "sha256": sha256_file(out_stratified_path),
            "size_bytes": out_stratified_path.stat().st_size,
            "record_count": total_reads,
        },
    }
    if out_pooled_path is not None:
        outputs_prov["pooled_fasta"] = {
            "path": str(out_pooled_path),
            "sha256": sha256_file(out_pooled_path),
            "size_bytes": out_pooled_path.stat().st_size,
            "record_count": total_reads,
        }
    if out_b73_gff_path is not None:
        outputs_prov["b73_gff"] = {
            "path": str(out_b73_gff_path),
            "sha256": sha256_file(out_b73_gff_path),
            "size_bytes": out_b73_gff_path.stat().st_size,
            "transcript_count": b73_gff_tx_count,
        }

    script_path = Path(__file__).resolve()
    provenance = {
        "schema": "wang2020_b73_selection_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": {
            "path": str(script_path),
            "sha256": sha256_file(script_path),
        },
        "command": list(command) if command is not None else list(sys.argv),
        "inputs": inputs_prov,
        "outputs": outputs_prov,
        "demux_summary": {
            "sample_columns": demux.sample_columns,
            "total_demux_rows": len(demux.rows),
            "by_stratum": demux.counts_by_stratum,
            "total_fl_counts_by_group": demux.fl_counts_by_group,
        },
        "gff_summary": gff_summary,
        "selection_summary": {
            "total_input_reads": total_reads,
            "selected_b73_reads": selected_b73,
            "excluded_reads": total_reads - selected_b73,
            "unmatched_records": counts_by_stratum[STRATUM_UNMATCHED],
            "counts_by_stratum": counts_by_stratum,
            "counts_by_reason": dict(sorted(counts_by_reason.items())),
        },
        "invariants": {
            "all_records_accounted_for": sum(counts_by_stratum.values()) == total_reads,
            "only_b73_only_admitted": True,
        },
    }
    _atomic_write_text(out_provenance_path, json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    return provenance


def _default_prefix(out_b73: Path) -> str:
    name = out_b73.name
    for suf in (".fa.gz", ".fasta.gz", ".fa", ".fasta"):
        if name.endswith(suf):
            return str(out_b73.parent / name[: -len(suf)])
    return str(out_b73)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flnc", required=True, type=Path, help="Input FLNC FASTA/FASTQ (.fa/.fq/.gz)")
    ap.add_argument("--demux", required=True, type=Path, help="F1maize.FINAL.demux_FL_count.txt")
    ap.add_argument("--gff", default=None, type=Path, help="F1maize.FINAL.gff")
    ap.add_argument("--read-stat", default=None, type=Path, help="Optional Cupcake read_stat.txt")
    ap.add_argument("--sample-map", default=None, type=Path, help="Optional sample->genotype map (JSON/TSV)")
    ap.add_argument("--barcode-map", default=None, type=Path, help="Optional primer/barcode/movie->sample map")
    ap.add_argument("--out-b73", required=True, type=Path, help="Output B73-only primary FASTA (.fa or .fa.gz)")
    ap.add_argument("--out-stratified", default=None, type=Path, help="Output all-record stratified TSV")
    ap.add_argument("--out-pooled", default=None, type=Path, help="Optional retained all-record stratified FASTA")
    ap.add_argument("--out-b73-gff", default=None, type=Path, help="Optional B73-only GFF output")
    ap.add_argument("--out-provenance", default=None, type=Path, help="Output SHA-256 provenance JSON")
    ap.add_argument(
        "--require-nonempty",
        action="store_true",
        help="Exit non-zero if zero B73-only reads are selected",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prefix = _default_prefix(args.out_b73)
    out_stratified = args.out_stratified or Path(f"{prefix}.stratified.tsv")
    out_provenance = args.out_provenance or Path(f"{prefix}.provenance.json")

    provenance = select_wang2020_b73_flnc(
        flnc_path=args.flnc,
        demux_path=args.demux,
        out_b73_path=args.out_b73,
        out_stratified_path=out_stratified,
        out_provenance_path=out_provenance,
        gff_path=args.gff,
        read_stat_path=args.read_stat,
        sample_map_path=args.sample_map,
        barcode_map_path=args.barcode_map,
        out_pooled_path=args.out_pooled,
        out_b73_gff_path=args.out_b73_gff,
        command=([sys.argv[0]] + list(argv)) if argv is not None else list(sys.argv),
    )
    if args.require_nonempty and provenance["selection_summary"]["selected_b73_reads"] == 0:
        print("select_wang2020_b73_flnc: zero B73-only reads selected", file=sys.stderr)
        return 2
    print(json.dumps(provenance["selection_summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
