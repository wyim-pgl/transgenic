"""Tests for the tile-advance rule and the region reference filter (no torch model needed)."""
import importlib, os, sys, types
from pathlib import Path


def load():
    for n in ("torch", "torch.nn", "torch.nn.functional", "numpy"):
        try:
            importlib.import_module(n)
        except ImportError:
            m = types.ModuleType(n); m.no_grad = lambda: (lambda f: f); sys.modules[n] = m
    for n in ("step4_core", "step4_pipeline"):
        sys.modules.setdefault(n, types.ModuleType(n))
    os.environ.setdefault("S4_DIR", "/nonexistent")
    sys.path.insert(0, str(Path(__file__).parent))
    return importlib.import_module("wg_recall_driver")


D = load()


class C:
    def __init__(self, s, e):
        self.start0, self.end0 = s, e


def adv(mode, status, cands, ws=1000):
    return D.next_advance(mode, status, cands, ws, 30720, 1000, 1500, 3072)


def test_fixed_mode_always_moves_one_stride():
    assert adv("fixed", "non-empty-valid", [C(1100, 1500)]) == 30720


def test_adaptive_keeps_stride_when_decode_passed_the_stride():
    assert adv("adaptive", "non-empty-valid", [C(2000, 3000), C(30000, 1000 + 31720)]) == 30720


def test_adaptive_restarts_before_last_gene_after_early_stop():
    assert adv("adaptive", "non-empty-valid", [C(2000, 3000), C(1000 + 20000, 1000 + 22000)]) == 20000 - 1500


def test_adaptive_uses_last_gene_end_when_its_start_is_too_close():
    assert adv("adaptive", "non-empty-valid", [C(1000 + 2000, 1000 + 9000)]) == 9000


def test_adaptive_never_moves_less_than_min_step_or_more_than_stride():
    assert adv("adaptive", "non-empty-valid", [C(1000 + 100, 1000 + 900)]) == 3072
    assert adv("adaptive", "non-empty-valid", [C(1000 + 31700, 1000 + 31719)]) == 30200


def test_adaptive_empty_moves_one_stride_and_dead_end_half():
    assert adv("adaptive", "empty", []) == 30720
    assert adv("adaptive", "grammar_dead_end", []) == 15360


def test_region_ref_keeps_only_genes_fully_inside(tmp_path):
    g = tmp_path / "r.gff3"
    rows = [("gene", 101, 500, "ID=g1"), ("mRNA", 101, 500, "ID=t1;Parent=g1"), ("CDS", 150, 300, "ID=c1;Parent=t1"),
            ("gene", 50, 400, "ID=g2"), ("mRNA", 50, 400, "ID=t2;Parent=g2"), ("CDS", 60, 90, "ID=c2;Parent=t2")]
    g.write_text("".join(f"Chr1\tx\t{t}\t{a}\t{b}\t.\t+\t.\t{at}\n" for t, a, b, at in rows))
    out = tmp_path / "o.gff3"
    assert D.region_ref_gff(g, out, "Chr1", 100, 1000) == 1
    txt = out.read_text()
    assert "ID=c1" in txt and "g2" not in txt


def _orig(valid_lens):
    return lambda ids, *a, **k: {"status": "non-empty-valid" if len(ids) in valid_lens else "grammar_dead_end", "n": len(ids)}


def test_fallback_not_used_when_first_result_validates():
    D.ALT_IDS[:] = [[0] * 5]; D.LAST.clear()
    assert D.validate_with_fallback(_orig({9}))([0] * 9)["n"] == 9 and "fallback" not in D.LAST


def test_fallback_takes_longest_validating_rejected_ending():
    D.ALT_IDS[:] = [[0] * 7, [0] * 5, [0] * 3]; D.LAST.clear()
    r = D.validate_with_fallback(_orig({5, 3}))([0] * 9)
    assert r["n"] == 5 and D.LAST["fallback"] == 2 and D.LAST["first_status"] == "grammar_dead_end"


def test_fallback_returns_original_failure_when_nothing_validates():
    D.ALT_IDS[:] = [[0] * 7]; D.LAST.clear()
    r = D.validate_with_fallback(_orig(set()))([0] * 9)
    assert r["status"] == "grammar_dead_end" and r["n"] == 9 and D.LAST["fallback"] == 0
