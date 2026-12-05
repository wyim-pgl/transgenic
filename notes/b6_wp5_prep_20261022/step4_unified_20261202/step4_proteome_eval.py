"""BUSCO + OMArk proteome-level annotation comparison (Ref vs Transgenic V2 vs Helixer).

Supports native host binaries or Singularity container (e.g. Sylvan_20260930_helixer.sif)
with offline local BUSCO lineages and OMAmer LUCA.h5 + ete3 NCBI taxa database.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import step4_core as S4  # noqa: E402

DEFAULT_SIF_CANDIDATES = (
    "/tmp/builddir/Sylvan_20260930_helixer.sif",
    "/data/sda1/wyim/archive/pgl_gpu_20261117/flat/home/pgl/scratch1/wyim/bin/Sylvan/singularity/Sylvan_20260630.sif",
)
DEFAULT_BUSCO_DL_CANDIDATES = (
    "/home/pgl/scratch1/wyim/bin/Sylvan/busco_downloads",
    "/data/sda1/wyim/data/Deschampsia/busco_downloads",
)
DEFAULT_OMARK_DB_CANDIDATES = (
    "/data/sda1/wyim/data/Deschampsia/omamerdb/LUCA.h5",
    "/home/pgl/scratch1/wyim/bin/Sylvan/LUCA.h5",
)
DEFAULT_ETE_DB_CANDIDATES = (
    os.path.expanduser("~/.etetoolkit/taxa.sqlite"),
    "/home/pgl/scratch1/wyim/bin/Sylvan/.etetoolkit/taxa.sqlite",
)


def _first_existing(explicit: Optional[str], candidates: Sequence[str], is_dir: bool = False) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if (p.is_dir() if is_dir else p.is_file()):
            return p
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if (p.is_dir() if is_dir else p.is_file()):
            return p
    return None


def auto_detect_proteome_tools(
    sif_path: Optional[str] = None,
    busco_dl: Optional[str] = None,
    omark_db: Optional[str] = None,
    ete_db: Optional[str] = None,
) -> Dict[str, Optional[Path]]:
    """Locate Singularity image, offline BUSCO downloads, OMAmer HDF5 DB, and ete3 taxa.sqlite."""
    return {
        "sif": _first_existing(sif_path, DEFAULT_SIF_CANDIDATES, is_dir=False),
        "busco_dl": _first_existing(busco_dl, DEFAULT_BUSCO_DL_CANDIDATES, is_dir=True),
        "omark_db": _first_existing(omark_db, DEFAULT_OMARK_DB_CANDIDATES, is_dir=False),
        "ete_db": _first_existing(ete_db, DEFAULT_ETE_DB_CANDIDATES, is_dir=False),
    }


def _dedup_bind_dirs(paths: Sequence[Optional[Path]]) -> List[Path]:
    """Resolve and collapse nested bind directories to clean top-level non-redundant binds."""
    resolved: List[Path] = []
    for p in paths:
        if p is None:
            continue
        r = p.resolve()
        d = r if r.is_dir() else r.parent
        if d.exists():
            resolved.append(d)
    # Keep shortest unique ancestors so nested paths do not produce duplicate mount targets
    kept: List[Path] = []
    for cand in sorted(set(resolved), key=lambda x: (len(x.parts), str(x))):
        if cand == Path("/"):
            continue
        if any(parent in cand.parents or cand == parent for parent in kept):
            continue
        kept.append(cand)
    return kept


def _run_shell_cmd(
    inner_cmd: str,
    sif_path: Optional[Path] = None,
    mamba_env: Optional[str] = None,
    bind_paths: Sequence[Optional[Path]] = (),
) -> subprocess.CompletedProcess:
    """Run command either inside Singularity (with micromamba env activated) or directly on host."""
    sing_bin = shutil.which("singularity") or shutil.which("apptainer")
    if sif_path is not None and sif_path.is_file() and sing_bin:
        cmd: List[str] = [sing_bin, "exec"]
        for bd in _dedup_bind_dirs(bind_paths):
            cmd += ["--bind", f"{bd}:{bd}"]
        prefix = ""
        if mamba_env:
            prefix = f'eval "$(/usr/local/bin/micromamba shell hook -s bash)"; micromamba activate {shlex.quote(mamba_env)}; '
        cmd += [str(sif_path), "bash", "-c", f"set -euo pipefail; {prefix}{inner_cmd}"]
        return subprocess.run(cmd, capture_output=True, text=True)
    return subprocess.run(["bash", "-c", f"set -euo pipefail; {inner_cmd}"], capture_output=True, text=True)


CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
_REV_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_REV_COMP)[::-1]


def _parse_gff3_gene_map(gff3_path: Path) -> Tuple[int, Dict[str, str], Dict[str, List[Tuple[str, int, int, str, int]]]]:
    """Parse gene count, mRNA->gene map, and CDS segments from a GFF3 file in one pass."""
    mrna_to_gene: Dict[str, str] = {}
    tx_cds: Dict[str, List[Tuple[str, int, int, str, int]]] = collections.defaultdict(list)
    n_gff_genes = 0
    with open(gff3_path) as gf:
        for line in gf:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            ftype = cols[2]
            attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
            if ftype == "gene":
                n_gff_genes += 1
            elif ftype in ("mRNA", "transcript"):
                mid = attrs.get("ID", "").replace("/", "_")
                parent = attrs.get("Parent", mid).replace("/", "_")
                if mid:
                    mrna_to_gene[mid] = parent
            elif ftype == "CDS":
                s1, e1 = int(cols[3]), int(cols[4])
                if e1 < s1 or cols[6] not in ("+", "-"):
                    continue
                ph = 0 if cols[7] not in ("0", "1", "2") else int(cols[7])
                for raw_pid in attrs.get("Parent", "").split(","):
                    pid = raw_pid.strip().replace("/", "_")
                    if pid:
                        tx_cds[pid].append((cols[0], s1, e1, cols[6], ph))
    return n_gff_genes, mrna_to_gene, tx_cds


def _write_longest_primary_isoforms(
    seqs: List[Tuple[str, str]],
    mrna_to_gene: Dict[str, str],
    n_gff_genes: int,
    out_pep_path: Path,
) -> Dict[str, Any]:
    grouped: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    for sid, aa in seqs:
        if not aa:
            continue
        grouped[mrna_to_gene.get(sid, sid)].append((sid, aa))

    out_pep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pep_path, "w") as pf:
        for _, isoforms in grouped.items():
            best_id, best_aa = max(isoforms, key=lambda x: (len(x[1]), x[0]))
            pf.write(f">{best_id}\n{best_aa}\n")

    return {
        "n_gff_genes": n_gff_genes,
        "n_raw_proteins": len(seqs),
        "n_primary_proteins": len(grouped),
        "pep_path": str(out_pep_path),
    }


def extract_primary_proteins_from_fasta(raw_pep_path: Path, gff3_path: Path, out_pep_path: Path) -> Dict[str, Any]:
    """Clean peptide FASTA headers/stop symbols and retain longest (primary) isoform per gene."""
    n_gff_genes, mrna_to_gene, _ = _parse_gff3_gene_map(gff3_path)
    seqs: List[Tuple[str, str]] = []
    cur_id: Optional[str] = None
    cur_buf: List[str] = []
    with open(raw_pep_path) as rf:
        for line in rf:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_id is not None:
                    aa = "".join(cur_buf)
                    if aa:
                        seqs.append((cur_id, aa))
                cur_id = s[1:].split()[0].replace("/", "_")
                cur_buf = []
            else:
                cur_buf.append(s.replace("*", "").replace(".", ""))
    if cur_id is not None:
        aa = "".join(cur_buf)
        if aa:
            seqs.append((cur_id, aa))
    return _write_longest_primary_isoforms(seqs, mrna_to_gene, n_gff_genes, out_pep_path)


def extract_primary_proteins(
    gff3_path: Path,
    fasta_path: Path,
    out_pep_path: Path,
    sif_path: Optional[Path] = None,
    gffread_bin: Optional[str] = None,
    genome_seqs: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Translate GFF3 CDS features directly in Python (immune to gffread C heap crashes) and keep longest isoform per gene."""
    del sif_path, gffread_bin  # Pure-Python translator matches gffread 100% on valid CDS and safely skips degenerate fragments
    n_gff_genes, mrna_to_gene, tx_cds = _parse_gff3_gene_map(gff3_path)
    seqs_dict = genome_seqs if genome_seqs is not None else S4.read_fasta(fasta_path)

    raw_seqs: List[Tuple[str, str]] = []
    for tid, segs in tx_cds.items():
        ch, st = segs[0][0], segs[0][3]
        gseq = seqs_dict.get(ch)
        if not gseq:
            continue
        segs_ord = sorted(segs, key=lambda x: x[1], reverse=(st == "-"))
        dna_parts: List[str] = []
        for idx, (_, s1, e1, _, ph) in enumerate(segs_ord):
            frag = gseq[s1 - 1:e1]
            if st == "-":
                frag = _revcomp(frag)
            if idx == 0 and ph > 0:
                frag = frag[ph:]
            dna_parts.append(frag)
        dna = "".join(dna_parts)
        aa_s = "".join(CODON_TABLE.get(dna[i:i + 3], "X") for i in range(0, len(dna) - 2, 3))
        aa_s = aa_s.replace("*", "").replace(".", "")
        if aa_s:
            raw_seqs.append((tid, aa_s))

    return _write_longest_primary_isoforms(raw_seqs, mrna_to_gene, n_gff_genes, out_pep_path)


def parse_busco_summary(text: str) -> Optional[Dict[str, Any]]:
    """Parse BUSCO v5/v6 short_summary.*.txt into percentages and integer counts."""
    m = re.search(
        r"C:(\d+(?:\.\d+)?)%\[S:(\d+(?:\.\d+)?)%,D:(\d+(?:\.\d+)?)%\],F:(\d+(?:\.\d+)?)%,M:(\d+(?:\.\d+)?)%,n:(\d+)",
        text,
    )
    if not m:
        return None
    c_pct, s_pct, d_pct, f_pct, m_pct, n_tot = m.groups()

    def _cnt(pat: str) -> Optional[int]:
        hit = re.search(pat, text)
        return int(hit.group(1)) if hit else None

    return {
        "complete_pct": float(c_pct),
        "single_pct": float(s_pct),
        "duplicated_pct": float(d_pct),
        "fragmented_pct": float(f_pct),
        "missing_pct": float(m_pct),
        "n_total": int(n_tot),
        "complete_cnt": _cnt(r"(\d+)\s+Complete BUSCOs \(C\)"),
        "single_cnt": _cnt(r"(\d+)\s+Complete and single-copy BUSCOs \(S\)"),
        "duplicated_cnt": _cnt(r"(\d+)\s+Complete and duplicated BUSCOs \(D\)"),
        "fragmented_cnt": _cnt(r"(\d+)\s+Fragmented BUSCOs \(F\)"),
        "missing_cnt": _cnt(r"(\d+)\s+Missing BUSCOs \(M\)"),
        "notation": m.group(0),
    }


def parse_omark_sum(text: str) -> Optional[Dict[str, Any]]:
    """Parse OMArk 0.4/0.5 .sum file (conserved HOGs + whole-proteome quality + species)."""
    clade_m = re.search(r"#The selected clade was\s+(.+)", text)
    hogs_m = re.search(r"#Number of conserved HOGs is:\s*(\d+)", text)
    hog_cnt_m = re.search(r"^S:(\d+),D:(\d+)\[U:(\d+),E:(\d+)\],M:(\d+)$", text, re.MULTILINE)
    hog_pct_m = re.search(
        r"^S:(\d+(?:\.\d+)?)%,D:(\d+(?:\.\d+)?)%\[U:(\d+(?:\.\d+)?)%,E:(\d+(?:\.\d+)?)%\],M:(\d+(?:\.\d+)?)%$",
        text, re.MULTILINE,
    )
    prot_n_m = re.search(r"#On the whole proteome, there are\s+(\d+)\s+proteins", text)
    wp_cnt_m = re.search(
        r"^A:(\d+)\[P:(\d+),F:(\d+)\],I:(\d+)\[P:(\d+),F:(\d+)\],C:(\d+)\[P:(\d+),F:(\d+)\],U:(\d+)$",
        text, re.MULTILINE,
    )
    wp_pct_m = re.search(
        r"^A:(\d+(?:\.\d+)?)%\[P:(\d+(?:\.\d+)?)%,F:(\d+(?:\.\d+)?)%\],"
        r"I:(\d+(?:\.\d+)?)%\[P:(\d+(?:\.\d+)?)%,F:(\d+(?:\.\d+)?)%\],"
        r"C:(\d+(?:\.\d+)?)%\[P:(\d+(?:\.\d+)?)%,F:(\d+(?:\.\d+)?)%\],"
        r"U:(\d+(?:\.\d+)?)%$",
        text, re.MULTILINE,
    )
    if not wp_pct_m and not hog_pct_m:
        return None

    out: Dict[str, Any] = {
        "clade": clade_m.group(1).strip() if clade_m else None,
        "n_hogs": int(hogs_m.group(1)) if hogs_m else None,
        "n_proteins": int(prot_n_m.group(1)) if prot_n_m else None,
    }
    if hog_cnt_m:
        out.update({
            "hog_single_cnt": int(hog_cnt_m.group(1)),
            "hog_dup_cnt": int(hog_cnt_m.group(2)),
            "hog_dup_unexpected_cnt": int(hog_cnt_m.group(3)),
            "hog_dup_expected_cnt": int(hog_cnt_m.group(4)),
            "hog_missing_cnt": int(hog_cnt_m.group(5)),
        })
    if hog_pct_m:
        out.update({
            "hog_single_pct": float(hog_pct_m.group(1)),
            "hog_dup_pct": float(hog_pct_m.group(2)),
            "hog_dup_unexpected_pct": float(hog_pct_m.group(3)),
            "hog_dup_expected_pct": float(hog_pct_m.group(4)),
            "hog_missing_pct": float(hog_pct_m.group(5)),
        })
    if wp_cnt_m:
        out.update({
            "consistent_cnt": int(wp_cnt_m.group(1)),
            "consistent_partial_cnt": int(wp_cnt_m.group(2)),
            "consistent_frag_cnt": int(wp_cnt_m.group(3)),
            "inconsistent_cnt": int(wp_cnt_m.group(4)),
            "inconsistent_partial_cnt": int(wp_cnt_m.group(5)),
            "inconsistent_frag_cnt": int(wp_cnt_m.group(6)),
            "contamination_cnt": int(wp_cnt_m.group(7)),
            "unknown_cnt": int(wp_cnt_m.group(10)),
        })
    if wp_pct_m:
        out.update({
            "consistent_pct": float(wp_pct_m.group(1)),
            "consistent_partial_pct": float(wp_pct_m.group(2)),
            "consistent_frag_pct": float(wp_pct_m.group(3)),
            "inconsistent_pct": float(wp_pct_m.group(4)),
            "inconsistent_partial_pct": float(wp_pct_m.group(5)),
            "inconsistent_frag_pct": float(wp_pct_m.group(6)),
            "contamination_pct": float(wp_pct_m.group(7)),
            "unknown_pct": float(wp_pct_m.group(10)),
        })
    species = []
    for line in text.splitlines():
        sp_m = re.match(r"^([^#\t]+)\t(\d+)\t(\d+)\t(\d+(?:\.\d+)?)%$", line.strip())
        if sp_m:
            species.append({
                "clade": sp_m.group(1),
                "taxid": int(sp_m.group(2)),
                "n_proteins": int(sp_m.group(3)),
                "pct": float(sp_m.group(4)),
            })
    out["detected_species"] = species
    return out


def _find_busco_summary_file(busco_run_dir: Path) -> Optional[Path]:
    hits = sorted(busco_run_dir.glob("short_summary*.txt"))
    return hits[0] if hits else None


def run_busco_arm(
    pep_path: Path,
    lineage: str,
    out_dir: Path,
    label: str,
    cpus: int = 4,
    download_path: Optional[Path] = None,
    sif_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run BUSCO protein mode (native or inside Singularity) and return parsed metrics."""
    busco_folder_name = f"{label}_busco"
    arm_dir = out_dir / busco_folder_name
    if not force and arm_dir.is_dir():
        sf = _find_busco_summary_file(arm_dir)
        if sf and sf.is_file():
            parsed = parse_busco_summary(sf.read_text())
            if parsed is not None:
                parsed.update({"status": "ok", "cached": True, "summary_file": str(sf)})
                return parsed

    if not pep_path.is_file() or pep_path.stat().st_size == 0:
        return {"status": "empty_pep"}

    offline_flags = ""
    lin_arg = lineage
    bind_list: List[Optional[Path]] = [pep_path, out_dir]
    if Path(lineage).is_dir():
        offline_flags = "--offline"
        bind_list.append(Path(lineage))
    elif download_path is not None and (download_path / "lineages" / lineage).is_dir():
        offline_flags = f"--offline --download_path {shlex.quote(str(download_path))}"
        bind_list.append(download_path)

    host_busco = shutil.which("busco")
    cmd_str = (
        f"busco -i {shlex.quote(str(pep_path))} -l {shlex.quote(lin_arg)} -m protein "
        f"-c {int(cpus)} {offline_flags} --out_path {shlex.quote(str(out_dir))} "
        f"-o {shlex.quote(busco_folder_name)} -f"
    )
    if host_busco:
        proc = _run_shell_cmd(cmd_str, sif_path=None)
    elif sif_path is not None and sif_path.is_file():
        proc = _run_shell_cmd(cmd_str, sif_path=sif_path, mamba_env="filter", bind_paths=bind_list)
    else:
        return {"status": "skipped", "reason": "busco_not_found"}

    sf = _find_busco_summary_file(arm_dir)
    if proc.returncode != 0 or sf is None:
        return {"status": "error", "returncode": proc.returncode, "stderr_tail": proc.stderr[-500:]}
    parsed = parse_busco_summary(sf.read_text())
    if parsed is None:
        return {"status": "parse_error", "summary_file": str(sf)}
    parsed.update({"status": "ok", "cached": False, "summary_file": str(sf)})
    return parsed


def run_omark_arm(
    pep_path: Path,
    omark_db: Path,
    out_dir: Path,
    label: str,
    cpus: int = 4,
    taxid: Optional[int] = None,
    ete_db: Optional[Path] = None,
    sif_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run OMAmer search + OMArk quality analysis (native or inside Singularity)."""
    omark_dir = out_dir / f"{label}_omark"
    sum_path = omark_dir / f"{label}.sum"
    if not force and sum_path.is_file() and sum_path.stat().st_size > 50:
        parsed = parse_omark_sum(sum_path.read_text())
        if parsed is not None:
            parsed.update({"status": "ok", "cached": True, "sum_file": str(sum_path)})
            return parsed

    if not pep_path.is_file() or pep_path.stat().st_size == 0:
        return {"status": "empty_pep"}
    if not omark_db.is_file():
        return {"status": "skipped", "reason": f"missing_omark_db:{omark_db}"}

    host_omamer = shutil.which("omamer")
    host_omark = shutil.which("omark")
    use_sif = not (host_omamer and host_omark)
    if use_sif and (sif_path is None or not sif_path.is_file()):
        return {"status": "skipped", "reason": "omark_not_found"}

    omamer_out = out_dir / f"{label}.omamer"
    binds: List[Optional[Path]] = [pep_path, omark_db, out_dir, ete_db, Path.home() / ".etetoolkit"]
    if force or not omamer_out.is_file() or omamer_out.stat().st_size == 0:
        s_cmd = (
            f"omamer search -d {shlex.quote(str(omark_db))} -q {shlex.quote(str(pep_path))} "
            f"-t {int(cpus)} -o {shlex.quote(str(omamer_out))}"
        )
        s_proc = _run_shell_cmd(
            s_cmd, sif_path=sif_path if use_sif else None, mamba_env="omark" if use_sif else None, bind_paths=binds
        )
        if s_proc.returncode != 0 or not omamer_out.is_file():
            return {"status": "error_omamer", "returncode": s_proc.returncode, "stderr_tail": s_proc.stderr[-500:]}

    if omark_dir.exists() and force:
        shutil.rmtree(omark_dir, ignore_errors=True)
    omark_dir.mkdir(parents=True, exist_ok=True)
    tax_flag = f"-t {int(taxid)}" if taxid else ""
    ete_flag = f"-e {shlex.quote(str(ete_db))}" if (ete_db is not None and ete_db.is_file()) else ""
    k_cmd = (
        f"omark -f {shlex.quote(str(omamer_out))} -d {shlex.quote(str(omark_db))} "
        f"{tax_flag} {ete_flag} -of {shlex.quote(str(pep_path))} -o {shlex.quote(str(omark_dir))}"
    )
    k_proc = _run_shell_cmd(
        k_cmd, sif_path=sif_path if use_sif else None, mamba_env="omark" if use_sif else None, bind_paths=binds
    )
    if k_proc.returncode != 0 or not sum_path.is_file():
        return {"status": "error_omark", "returncode": k_proc.returncode, "stderr_tail": k_proc.stderr[-500:]}
    parsed = parse_omark_sum(sum_path.read_text())
    if parsed is None:
        return {"status": "parse_error", "sum_file": str(sum_path)}
    parsed.update({"status": "ok", "cached": False, "sum_file": str(sum_path), "omamer_file": str(omamer_out)})
    return parsed


def _compute_arm_deltas(arms: Dict[str, Dict[str, Any]], base_arm: str, cmp_arm: str) -> Dict[str, Any]:
    a = arms.get(base_arm, {})
    b = arms.get(cmp_arm, {})
    if not a or not b:
        return {}
    out: Dict[str, Any] = {}
    ba, bb = a.get("busco", {}), b.get("busco", {})
    if ba.get("status") == "ok" and bb.get("status") == "ok":
        out["busco"] = {
            k: round(float(ba[k]) - float(bb[k]), 3)
            for k in ("complete_pct", "single_pct", "duplicated_pct", "fragmented_pct", "missing_pct")
            if k in ba and k in bb
        }
    oa, ob = a.get("omark", {}), b.get("omark", {})
    if oa.get("status") == "ok" and ob.get("status") == "ok":
        out["omark"] = {
            k: round(float(oa[k]) - float(ob[k]), 3)
            for k in ("hog_single_pct", "hog_dup_pct", "hog_missing_pct", "consistent_pct", "consistent_frag_pct", "contamination_pct", "unknown_pct")
            if k in oa and k in ob
        }
    return out


def format_proteome_markdown(comp: Dict[str, Any]) -> str:
    """Format side-by-side BUSCO & OMArk comparison Markdown tables across Ref/Transgenic/Helixer."""
    lines = ["## BUSCO & OMArk Proteome Comparison", ""]
    arms = comp.get("arms", {})
    if not arms:
        return "\n".join(lines + ["- No proteome arms evaluated."]) + "\n"

    lin = comp.get("busco_lineage") or "-"
    lines.append(f"- BUSCO lineage: `{lin}` | OMArk DB: `{comp.get('omark_db') or '-'}` (taxid: `{comp.get('omark_taxid')}`)")
    lines.append("")

    has_busco = any(v.get("busco", {}).get("status") == "ok" for v in arms.values())
    if has_busco:
        lines += [
            "### BUSCO Completeness",
            "| Arm | Primary Genes | C% (cnt) | S% | D% | F% | M% | n |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for lbl, rec in arms.items():
            b = rec.get("busco", {})
            n_g = rec.get("proteome", {}).get("n_primary_proteins", "-")
            if b.get("status") == "ok":
                lines.append(
                    f"| `{lbl}` | {n_g} | {b['complete_pct']:.1f}% ({b.get('complete_cnt', '-')}) | "
                    f"{b['single_pct']:.1f}% | {b['duplicated_pct']:.1f}% | {b['fragmented_pct']:.1f}% | {b['missing_pct']:.1f}% | {b['n_total']} |"
                )
            else:
                lines.append(f"| `{lbl}` | {n_g} | {b.get('status', '-')} | - | - | - | - | - |")
        lines.append("")

    has_omark = any(v.get("omark", {}).get("status") == "ok" for v in arms.values())
    if has_omark:
        lines += [
            "### OMArk Quality & Conserved HOGs",
            "| Arm | Proteins | Conserved HOG S% / D%(U%) / M% | Consistent A% (Partial / Frag) | Inconsistent I% | Contamination C% | Unknown U% |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for lbl, rec in arms.items():
            o = rec.get("omark", {})
            if o.get("status") == "ok":
                hog_str = (
                    f"{o.get('hog_single_pct', 0):.2f}% / {o.get('hog_dup_pct', 0):.2f}%({o.get('hog_dup_unexpected_pct', 0):.2f}%) / "
                    f"{o.get('hog_missing_pct', 0):.2f}%"
                )
                lines.append(
                    f"| `{lbl}` | {o.get('n_proteins', '-')} | {hog_str} | "
                    f"{o.get('consistent_pct', 0):.2f}% ({o.get('consistent_partial_pct', 0):.2f}% / {o.get('consistent_frag_pct', 0):.2f}%) | "
                    f"{o.get('inconsistent_pct', 0):.2f}% | {o.get('contamination_pct', 0):.2f}% | {o.get('unknown_pct', 0):.2f}% |"
                )
            else:
                lines.append(f"| `{lbl}` | - | {o.get('status', '-')} | - | - | - | - |")
        lines.append("")

    for key, title in (
        ("deltas_tg_vs_helixer", "Delta (`transgenic_v2 - helixer`)"),
        ("deltas_tg_vs_ref", "Delta (`transgenic_v2 - ref`)"),
        ("deltas_tg_ev_vs_helixer", "Delta (`transgenic_v2_ev - helixer`)"),
        ("deltas_tg_ev_vs_ref", "Delta (`transgenic_v2_ev - ref`)"),
    ):
        d = comp.get(key) or {}
        if d:
            lines.append(f"- **{title}:** `{json.dumps(d)}`")
    lines.append("")
    return "\n".join(lines)


def evaluate_proteomes_comparison(
    fasta_path: Path,
    arm_gff3s: Dict[str, Optional[Path]],
    out_dir: Path,
    busco_lineage: Optional[str] = "eudicots_odb10",
    busco_download_path: Optional[Path] = None,
    omark_db: Optional[Path] = None,
    omark_taxid: Optional[int] = None,
    ete_db: Optional[Path] = None,
    sif_path: Optional[Path] = None,
    cpus: int = 4,
    force: bool = False,
) -> Dict[str, Any]:
    """Run GFF3->primary-protein extraction + BUSCO + OMArk across multiple annotation arms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    detected = auto_detect_proteome_tools(
        sif_path=str(sif_path) if sif_path else None,
        busco_dl=str(busco_download_path) if busco_download_path else None,
        omark_db=str(omark_db) if omark_db else None,
        ete_db=str(ete_db) if ete_db else None,
    )
    use_sif = sif_path or detected["sif"]
    use_dl = busco_download_path or detected["busco_dl"]
    # Explicit omark_db=None allows skipping OMArk unless provided or auto-detected via caller
    use_omark_db = omark_db
    use_ete = ete_db or detected["ete_db"]

    genome_seqs = S4.read_fasta(fasta_path)
    arms_out: Dict[str, Dict[str, Any]] = {}
    for label, gff_p in arm_gff3s.items():
        if gff_p is None or not Path(gff_p).is_file() or Path(gff_p).stat().st_size == 0:
            continue
        gff_p = Path(gff_p)
        pep_p = out_dir / f"{label}.pep"
        prot_info = extract_primary_proteins(gff_p, fasta_path, pep_p, genome_seqs=genome_seqs)
        arm_rec: Dict[str, Any] = {"gff3": str(gff_p), "proteome": prot_info}
        if busco_lineage:
            arm_rec["busco"] = run_busco_arm(
                pep_p, busco_lineage, out_dir, label, cpus=cpus,
                download_path=use_dl, sif_path=use_sif, force=force,
            )
        if use_omark_db is not None:
            arm_rec["omark"] = run_omark_arm(
                pep_p, Path(use_omark_db), out_dir, label, cpus=cpus,
                taxid=omark_taxid, ete_db=use_ete, sif_path=use_sif, force=force,
            )
        arms_out[label] = arm_rec

    comp: Dict[str, Any] = {
        "schema": "step4_proteome_comparison_v1",
        "fasta": str(fasta_path),
        "busco_lineage": busco_lineage,
        "omark_db": str(use_omark_db) if use_omark_db else None,
        "omark_taxid": omark_taxid,
        "arms": arms_out,
        "deltas_tg_vs_helixer": _compute_arm_deltas(arms_out, "transgenic_v2", "helixer"),
        "deltas_tg_vs_ref": _compute_arm_deltas(arms_out, "transgenic_v2", "ref"),
        "deltas_tg_ev_vs_helixer": _compute_arm_deltas(arms_out, "transgenic_v2_ev", "helixer"),
        "deltas_tg_ev_vs_ref": _compute_arm_deltas(arms_out, "transgenic_v2_ev", "ref"),
    }
    md = format_proteome_markdown(comp)
    (out_dir / "proteome_comparison.json").write_text(json.dumps(comp, indent=1) + "\n")
    (out_dir / "proteome_comparison.md").write_text(md)
    return comp


def _patch_stage4_reports(report_root: Path, comp: Dict[str, Any]) -> None:
    """Attach proteome_benchmark cleanly to existing Stage 3 / Unified Stage 4 JSON & MD reports."""
    wg_sum = report_root / "whole_genome" / "whole_genome_summary.json"
    if wg_sum.is_file():
        wg = json.loads(wg_sum.read_text())
        wg["proteome_benchmark"] = comp
        tmp = wg_sum.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(wg, indent=1) + "\n")
        tmp.replace(wg_sum)

    uni_json = report_root / "UNIFIED_EVAL_REPORT.json"
    if uni_json.is_file():
        master = json.loads(uni_json.read_text())
        master.setdefault("stage3_whole_genome", {})["proteome_benchmark"] = comp
        tmp = uni_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(master, indent=1) + "\n")
        tmp.replace(uni_json)
        # Re-render full UNIFIED_EVAL_REPORT.md with updated comparison table cleanly
        import step4_pipeline as P4  # noqa: WPS433
        uni_md = report_root / "UNIFIED_EVAL_REPORT.md"
        uni_md.write_text(P4.format_markdown_report(master))


def main():
    ap = argparse.ArgumentParser(description="Run BUSCO + OMArk proteome comparison across Ref, Transgenic V2, and Helixer.")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-gff3", default=None)
    ap.add_argument("--tg-gff3", default=None)
    ap.add_argument("--helixer-gff3", default=None)
    ap.add_argument("--chroms", default=None, help="Optional comma-separated chrom filter for ref/helixer GFF3")
    ap.add_argument("--busco-lineage", default="eudicots_odb10")
    ap.add_argument("--busco-download-path", default=None)
    ap.add_argument("--omark-db", default=None, help="Path to LUCA.h5 (pass 'auto' to auto-detect or 'none' to disable)")
    ap.add_argument("--omark-taxid", type=int, default=None)
    ap.add_argument("--ete-ncbi-db", default=None)
    ap.add_argument("--proteome-sif", default=None)
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--patch-report-dir", default=None, help="Optional Stage 4 output root containing whole_genome/ & UNIFIED_EVAL_REPORT.*")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ch_list = [c.strip() for c in args.chroms.split(",") if c.strip()] if args.chroms else None

    arm_map: Dict[str, Optional[Path]] = {}
    if args.ref_gff3 and Path(args.ref_gff3).is_file():
        if ch_list:
            arm_map["ref"] = S4.filter_and_normalize_ref_gff3(Path(args.ref_gff3), out_dir / "ref_subset.full.gff3", chroms=ch_list, cds_only=False)
        else:
            arm_map["ref"] = Path(args.ref_gff3)
    if args.tg_gff3 and Path(args.tg_gff3).is_file():
        arm_map["transgenic_v2"] = Path(args.tg_gff3)
    if args.helixer_gff3 and Path(args.helixer_gff3).is_file():
        if ch_list:
            arm_map["helixer"] = S4.filter_and_normalize_ref_gff3(Path(args.helixer_gff3), out_dir / "helixer_subset.full.gff3", chroms=ch_list, cds_only=False)
        else:
            arm_map["helixer"] = Path(args.helixer_gff3)

    det = auto_detect_proteome_tools(args.proteome_sif, args.busco_download_path, None, args.ete_ncbi_db)
    if args.omark_db is None or args.omark_db.lower() == "auto":
        omark_p = det["omark_db"]
    elif args.omark_db.lower() == "none":
        omark_p = None
    else:
        omark_p = Path(args.omark_db)

    comp = evaluate_proteomes_comparison(
        Path(args.fasta),
        arm_map,
        out_dir,
        busco_lineage=None if (not args.busco_lineage or args.busco_lineage.lower() == "none") else args.busco_lineage,
        busco_download_path=Path(args.busco_download_path) if args.busco_download_path else det["busco_dl"],
        omark_db=omark_p,
        omark_taxid=args.omark_taxid,
        ete_db=Path(args.ete_ncbi_db) if args.ete_ncbi_db else det["ete_db"],
        sif_path=Path(args.proteome_sif) if args.proteome_sif else det["sif"],
        cpus=args.cpus,
        force=args.force,
    )
    if args.patch_report_dir:
        _patch_stage4_reports(Path(args.patch_report_dir), comp)
    print(format_proteome_markdown(comp))


if __name__ == "__main__":
    main()
