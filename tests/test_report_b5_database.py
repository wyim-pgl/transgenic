"""Population accounting must deduplicate loci and detect illegal memberships."""
import importlib.util
from pathlib import Path

import duckdb
import pytest

spec = importlib.util.spec_from_file_location('report_b5', Path(__file__).resolve().parents[1] / 'scripts/report_b5_database.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


@pytest.fixture
def con():
    c = duckdb.connect()
    c.sql('CREATE TABLE gene_split(species_id VARCHAR,gene_id VARCHAR,split VARCHAR,strict_holdout BOOLEAN)')
    c.sql('CREATE TABLE gene_key_map(species_id VARCHAR,gene_id VARCHAR,start0 INT,end0 INT)')
    c.sql('CREATE TABLE geneList(species_id VARCHAR,gene_id VARCHAR,split VARCHAR,is_rc BOOLEAN)')
    c.sql('CREATE TABLE window_genes(species_id VARCHAR,window_id VARCHAR,gene_id VARCHAR,is_rc BOOLEAN)')
    c.sql("INSERT INTO gene_split VALUES ('s','a','test',true),('s','b','test',false),('s','c','train',false)")
    c.sql("INSERT INTO gene_key_map VALUES ('s','a',0,100),('s','b',0,200),('s','c',0,50)")
    c.sql("INSERT INTO geneList VALUES ('s','w','test',false),('s','w','test',true),('s','v','test',false)")
    c.sql("INSERT INTO window_genes VALUES ('s','w','a',false),('s','w','a',true),('s','v','a',false),('s','w','c',false)")
    yield c
    c.close()


def test_population_deduplicates_rc_and_tiers_and_keeps_gene_split_distinct(con):
    p = report.evaluation_population(con)
    assert p['split_totals']['test'] == dict(assigned_genes=2, ever_labelled_genes=1, pct=50.0, strict_assigned=1, strict_ever_labelled=1)
    assert p['test_gene_length_nt']['s']['unlabelled']['median'] == 200
    assert {(r['gene_split'], r['tile_split'], r['unique_genes']) for r in p['gene_split_by_tile_split']} == {('train','test',1), ('test','test',1)}
    assert all(report.labelled_gene_checks(con).values())


@pytest.mark.parametrize('split', ['train','valid'])
def test_illegal_label_and_strict_holdout_are_detected(con, split):
    con.execute('UPDATE geneList SET split=?', [split])
    checks = report.labelled_gene_checks(con)
    assert not checks['no_gene_labelled_below_its_split']
    assert not checks['no_strict_holdout_labelled_outside_test']
    assert checks['no_orphan_window_genes']


def test_orphan_rc_membership_is_not_hidden_by_forward_row(con):
    con.sql('DELETE FROM geneList WHERE is_rc')
    assert not report.labelled_gene_checks(con)['no_orphan_window_genes']


def test_order_audit_distinguishes_ties_decreasing_coordinates_and_unknown(con):
    con.sql('CREATE TABLE rejected_records(species_id VARCHAR,gene_id VARCHAR,reason VARCHAR)')
    for reason in ['((12, 34) after (12, 34))', '((12, 34) after (56, 78))', 'unknown']:
        con.execute('INSERT INTO rejected_records VALUES (?,?,?)', ['s','w', 'window gene blocks out of canonical order '+reason])
    a = report.canonical_order_audit(con)
    assert (a['rejected_tiles'], a['equal_span_ties'], a['decreasing_spans'], a['unparsed_or_unexpected']) == (3,1,1,1)


def _t1_audit_con():
    c = duckdb.connect()
    c.sql('CREATE TABLE gene_split(species_id VARCHAR,gene_id VARCHAR,split VARCHAR,strict_holdout BOOLEAN)')
    c.sql('CREATE TABLE gene_key_map(species_id VARCHAR,gene_id VARCHAR,start0 INT,end0 INT)')
    c.sql('CREATE TABLE tile_blocks(species_id VARCHAR,chromosome VARCHAR,start0 INT,end0 INT,split VARCHAR)')
    c.sql('CREATE TABLE geneList(species_id VARCHAR,gene_id VARCHAR,chromosome VARCHAR,start INT,fin INT,split VARCHAR,is_rc BOOLEAN)')
    c.sql('CREATE TABLE window_genes(species_id VARCHAR,window_id VARCHAR,gene_id VARCHAR,is_rc BOOLEAN)')
    c.sql("INSERT INTO tile_blocks VALUES ('s','Chr1',0,30000,'train'),('s','Chr1',30000,70000,'valid'),('s','Chr1',70000,110000,'test')")
    c.sql("INSERT INTO gene_split VALUES "
          "('s','g_tr_over','train',false),('s','g_val1','valid',false),"
          "('s','g_val2','valid',false),('s','g_val_over','valid',false),('s','g_test1','test',true)")
    c.sql("INSERT INTO gene_key_map VALUES "
          "('s','g_tr_over',25000,26000),('s','g_val1',35000,36000),"
          "('s','g_val2',45000,46000),('s','g_val_over',65000,66000),('s','g_test1',75000,76000)")
    # w_train: pure train; w_over_valid: overhangs train [0,30000) & valid [30000,70000);
    # w_clean_valid: pure valid; w_over_test: overhangs valid & test.
    c.sql("INSERT INTO geneList VALUES "
          "('s','w_train','Chr1',0,30720,'train',false),"
          "('s','w_over_valid','Chr1',20000,50720,'valid',false),"
          "('s','w_over_valid','Chr1',20000,50720,'valid',true),"
          "('s','w_clean_valid','Chr1',31000,61720,'valid',false),"
          "('s','w_over_test','Chr1',60000,90720,'test',false)")
    c.sql("INSERT INTO window_genes VALUES "
          "('s','w_train','g_tr_over',false),"
          "('s','w_over_valid','g_tr_over',false),('s','w_over_valid','g_tr_over',true),"
          "('s','w_over_valid','g_val1',false),('s','w_over_valid','g_val1',true),"
          "('s','w_clean_valid','g_val2',false),"
          "('s','w_over_test','g_val_over',false),('s','w_over_test','g_test1',false)")
    return c


def test_t1_overhang_audit_and_eval_split_gated_flag_and_separate_cross_split_genes():
    c = _t1_audit_con()
    try:
        audit = report.t1_overhang_audit(c)
        assert audit['tile_blocks_available'] is True
        assert audit['has_overhang_leak'] is True
        val = audit['by_tile_split']['valid']
        assert val['forward_tiles'] == 2
        assert val['overhang_cross_block_tiles'] == 1
        assert val['overhang_train_block_tiles'] == 1
        assert val['t1a_overlapping_train_tile_rows'] == 1
        assert val['overhang_tiles_with_labelled_train_gene'] == 1
        assert val['overhang_labelled_train_unique_genes'] == 1
        tst = audit['by_tile_split']['test']
        assert tst['overhang_tiles_with_cross_split_gene'] == 1
        flagged = {r['window_id']: r for r in audit['flagged_overhang_tiles']}
        assert flagged['w_over_valid']['labelled_train_gene_ids'] == ['g_tr_over']
        assert flagged['w_over_test']['other_cross_split_genes'] == [('g_val_over', 'valid')]

        gated = report.eval_split_gated(c)
        g_val = gated['by_tile_split']['valid']
        assert g_val['assigned_genes'] == 3
        assert g_val['ungated']['unique_genes'] == 3
        assert g_val['ungated']['by_gene_split_unique'] == {'train': 1, 'valid': 2}
        assert g_val['gated_matching_split']['unique_genes'] == 2
        assert g_val['gated_matching_split']['excluded_train_unique_genes'] == 1
        assert g_val['t1_clean']['forward_tiles'] == 1
        assert g_val['t1_clean']['gated_unique_genes'] == 1

        g_test = gated['by_tile_split']['test']
        assert g_test['ungated']['unique_genes'] == 2
        assert g_test['gated_matching_split']['unique_genes'] == 1
        assert g_test['gated_matching_split']['excluded_cross_split_instances'] == 1

        # After removing overhanging cross-split genes (post-#76 masking), audit becomes clean
        c.sql("DELETE FROM window_genes WHERE (window_id='w_over_valid' AND gene_id='g_tr_over') "
              "OR (window_id='w_over_test' AND gene_id='g_val_over')")
        clean_audit = report.t1_overhang_audit(c)
        assert clean_audit['has_overhang_leak'] is False
        assert clean_audit['flagged_overhang_tiles'] == []
        clean_gated = report.eval_split_gated(c)
        assert clean_gated['by_tile_split']['valid']['gated_matching_split']['excluded_train_instances'] == 0
        assert clean_gated['by_tile_split']['valid']['gated_matching_split']['unique_genes'] == 2
    finally:
        c.close()


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("CDS features 200 > 150", "cds_cap"),
        ("CDS 200 > 150", "cds_cap"),
        ("five_prime_UTR features 51 > 50", "other"),
        ("no CDS: a GSF label requires at least one coding transcript", "no_cds"),
    ],
)
def test_classify_cds_cap_matches_legacy_and_gsf_contract_formats(reason, expected):
    assert report.classify(reason) == expected


def test_classify_cds_cap_against_live_gsf_contract_check_caps():
    n_cds = report.gc.CAPS["CDS"] + 1
    feats = ";".join(f"{i * 10}|CDS{i + 1}|{i * 10 + 3}|+|A" for i in range(n_cds))
    tx = "|".join(f"CDS{i + 1}" for i in range(n_cds))
    gsf = f"{feats}>{tx}"
    with pytest.raises(report.gc.CapError) as raised:
        report.gc.check_caps(gsf)
    assert str(raised.value) == f"CDS features {n_cds} > {report.gc.CAPS['CDS']}"
    assert report.classify(str(raised.value)) == "cds_cap"


def test_eval_tile_context_handles_unbacked_tiles_and_missing_tile_blocks():
    c = _t1_audit_con()
    try:
        # Add a valid tile outside any tile_blocks span: not overhanging, but also not in t1_clean.
        c.sql("INSERT INTO geneList VALUES ('s','w_no_block','Chr1',200000,230720,'valid',false)")
        c.sql("INSERT INTO window_genes VALUES ('s','w_no_block','g_val2',false)")

        caps, tile_rows, overhang_meta, memberships = report._eval_tile_context(c)
        assert caps["has_tile_blocks"] is True
        assert ("s", "w_no_block") not in overhang_meta
        assert len(tile_rows) == 4
        assert len(memberships) == 6

        audit = report.t1_overhang_audit(c)
        gated = report.eval_split_gated(c)
        assert audit["by_tile_split"]["valid"]["forward_tiles"] == 3
        assert gated["by_tile_split"]["valid"]["forward_tiles"] == 3
        # Only w_clean_valid has matching tile_blocks coverage without overhang or cross-split genes.
        assert gated["by_tile_split"]["valid"]["t1_clean"]["forward_tiles"] == 1

        # Without tile_blocks table, both functions degrade consistently without schema breakage.
        c.sql("DROP TABLE tile_blocks")
        audit_no_tb = report.t1_overhang_audit(c)
        gated_no_tb = report.eval_split_gated(c)
        assert audit_no_tb["tile_blocks_available"] is False
        assert audit_no_tb["by_tile_split"]["valid"]["overhang_cross_block_tiles"] is None
        assert "t1_clean" not in gated_no_tb["by_tile_split"]["valid"]
    finally:
        c.close()
