"""Run the Chr5 shell branch with cached tiles and tiny GFF3 inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

NOTES = Path(__file__).resolve().parents[1] / "notes" / "b6_wp5_prep_20261022"
SCRIPT = NOTES / "dev_rc_seggate_20261205" / "run_ep4_phase_b.sh"
HEADER = "##gff-version 3\n"


@pytest.mark.parametrize("missing_export", [False, True])
def test_chr5_rescores_old_summary_and_only_rebuilds_missing_exports(tmp_path, missing_export):
    a2 = tmp_path / "a2"
    d = a2 / SCRIPT.parent.name
    output = d / "out" / "ep4_3727029_phase_b_20261209"
    summary = output / "cmp_chr5_unseen_4mb" / "ep4_chr5_unseen_4mb_summary.json"

    def write(path, text="{}"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    for bundle in ("holdout", "cohort180", "valid240"):
        write(output / f"{bundle}_b2_eos05" / "scores_seg050.json")
    write(output / "dev_boundary_stage/dev_audit/dev_boundary_stage_audit.json")
    for arm in ("C5T_B1_D2", "C5T_B23_D2", "C5T_B4_D2", "C5T_CEN_D2"):
        arm_dir = output / "chr5_d2_arms" / arm / "whole_genome"
        write(arm_dir / "summary.json")
        write(arm_dir / "tiles.jsonl", "{}\n")

    seg = output / "chr5_dn_d2_seggate"
    write(seg / "chr4_seggate_summary.json")
    write(seg / "dn_d2_seg050/pred.cds_only.gff3", HEADER)
    if not missing_export:
        write(seg / "dn_d2_thr000/pred.cds_only.gff3", HEADER)
    write(d / "out/ep4_3727029_20261209/chr5_oof_rc/dag_de_novo/pred.cds_only.gff3", HEADER)
    write(d / "out/chr5_unseen_20261208/helixer_chr5.gff3", HEADER)
    write(summary, '{"old_scores": true}')
    fasta, reference = tmp_path / "ref.fa", tmp_path / "ref.gff3"
    write(fasta, ">Chr5\n" + "A" * 120 + "\n")
    write(reference, HEADER)
    (a2 / "step4_unified_20261202").symlink_to(NOTES / "step4_unified_20261202", target_is_directory=True)
    (a2 / "boundary_refine_20261107").mkdir()
    (a2 / "boundary_refine_20261107/frozen_v2").symlink_to(
        NOTES / "a2_boundary_refine_20261107/v2s", target_is_directory=True,
    )

    # The shell runs its real CPU scorer. Only the prediction exporter is stubbed.
    python = tmp_path / "python"
    write(python, f"""#!{sys.executable}
import os, pathlib, sys
if pathlib.Path(sys.argv[1]).name != "eval_chr4_seggate.py":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
root = pathlib.Path(sys.argv[sys.argv.index("--out-dir") + 1])
p = root / "dn_d2_thr000/pred.cds_only.gff3"
p.parent.mkdir(parents=True)
p.write_text({HEADER!r})
(root / "exporter_called").touch()
""")
    python.chmod(0o755)
    env = {
        **os.environ, "A2": str(a2), "PY": str(python), "FA": str(fasta),
        "REF": str(reference), "RUN_WG": "0", "RUN_B5": "0", "RUN_B6": "0",
        "PYTHONPATH": os.pathsep.join((str(SCRIPT.parent), os.environ.get("PYTHONPATH", ""))),
    }

    proc = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=30)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(summary.read_text())
    assert report["scoring_version"] == "cds-span-union-v1"
    assert "old_scores" not in report
    assert set(report["arms"]) == {"ep4_dn_d2_raw", "ep4_dn_d2_seg050", "ep4_dag_de_novo", "helixer"}
    assert (seg / "exporter_called").exists() == missing_export
