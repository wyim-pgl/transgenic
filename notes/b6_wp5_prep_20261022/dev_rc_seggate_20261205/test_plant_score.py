"""Synthetic controls for the preregistered CDS unit, gene counts and paired blocks."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import plant_score as sc


class ExactStructures(unittest.TestCase):
    def test_gene_parent_unique_cds_and_separate_stops(self):
        genome = {"a":"ATGAAATAA"+"A"*6+"TTATTTCAT"}
        rows = [
            ("gene",1,9,"+","ID=g"),
            ("CDS",1,6,"+","Parent=g"),
            ("stop_codon",7,9,"+","Parent=g"),
            ("gene",16,24,"-","ID=h"),
            ("mRNA",16,24,"-","ID=h1;Parent=h"),
            ("CDS",19,24,"-","Parent=h1"),
            ("stop_codon",16,18,"-","Parent=h1"),
            ("mRNA",16,24,"-","ID=h2;Parent=h"),
            ("CDS",16,24,"-","Parent=h2"),
            ("stop_codon",16,18,"-","Parent=h2"),
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"tx.gff3"
            p.write_text("".join(f"a\tt\t{k}\t{a}\t{b}\t.\t{st}\t.\t{at}\n" for k,a,b,st,at in rows))
            genes, phases, audit = sc.read_models(p, genome)
            self.assertEqual(len(genes), 2)
            self.assertEqual(len(phases), 2)
            self.assertEqual(audit["extended_stop"], 2)
            self.assertEqual(set(phases), {("a","+",((0,9),)),("a","-",((15,24),))})
            self.assertEqual({sc.coding_dna(genome, k) for k in phases}, {"ATGAAATAA"})
            p.write_text(p.read_text().replace("Parent=h1","Parent=missing"))
            with self.assertRaises(ValueError):
                sc.read_models(p, genome)

    def test_counts_fusion_split_and_overlap(self):
        x = ("a","+",((0,10),))
        y = ("a","+",((15,20),))
        z = ("a","+",((0,10),(15,20)))
        ref = {"x":{x},"y":{y}}
        pred = {"p":{z}}
        qc = sc.gene_diagnostics(ref,pred)
        self.assertEqual((qc["missed_genes"],qc["fused_tx"]), (0,1))
        self.assertEqual(sc.gene_diagnostics(pred,ref)["split_genes"],1)
        self.assertEqual(sc.bp_counts({x,y},{z}), (15,15,15))
        self.assertEqual(sc.bp_counts({x},{("a","-",x[2])}), (0,10,10))
        self.assertEqual(sc.metric(1,1,2)["f1"], 2/3)
        self.assertIsNone(sc.metric(0,0,0)["f1"])

    def test_bootstrap_includes_empty_blocks_and_crossers_once(self):
        genome={"a":"A"*15,"b":"A"*4}
        order = sc.block_index(genome, size=5)
        x=("a","+",((4,6),(9,12)))
        y=("b","-",((1,4),))
        c=sc.block_counts({x},{x,y},order,size=5)
        self.assertEqual(c.shape,(4,3))
        self.assertEqual(c.tolist(),[[1,1,1],[0,0,0],[0,0,0],[0,1,0]])
        w=sc.weights(order, reps=400)
        self.assertTrue(np.all(w[:, 3]==1))
        self.assertTrue(np.all(w[:,:3].sum(axis=1)==3))
        np.testing.assert_equal(w,sc.weights(order,reps=400))
        self.assertTrue(np.all(sc.replicates(c,w)==sc.replicates(c,w)))
    def test_exact_agreement_with_old_code_and_separate_strand_groups(self):
        import cache_ep4_chrom as original
        genome={"Chr4":"ATGAAATAA"*10}
        def text(rows):
            lines=[]
            for i,(st,blocks) in enumerate(rows):
                for k,attr in [("gene",f"ID=g{i}"),("mRNA",f"ID=t{i};Parent=g{i}")]:
                    lines.append(f"Chr4\tx\t{k}\t1\t90\t.\t{st}\t.\t{attr}\n")
                for a,b in blocks:
                    lines.append(f"Chr4\tx\tCDS\t{a}\t{b}\t.\t{st}\t0\tParent=t{i}\n")
            return "".join(lines)
        with tempfile.TemporaryDirectory() as d:
            p,q=Path(d)/"ref.gff",Path(d)/"pred.gff"
            first=("+",[(1,9),(20,24)])
            p.write_text(text([first,first,("-",[(12,26)])]))
            q.write_text(text([first,("+",[(55,67)]),("-",[(12,24)])]))
            old=original.S4.score_whole_genome_cds(p,q)
            r,s=[set(sc.read_models(k,genome)[1]) for k in (p,q)]
            new=sc.structures(r,s)
            for name,key in [("tx","cds_tx_exact"),("exon","interval_f1"),("ic","intron_chain_exact"),("cds_bp","cds_bp_f1")]:
                self.assertEqual(new[name]["f1"],old[key])
            self.assertEqual((new["tx"]["tp"],new["tx"]["pred"],new["tx"]["ref"]), (1,3,2))
            self.assertEqual(new["intron"]["f1"],1)
            self.assertEqual(new["single"]["f1"],0)

    def test_stop_without_phase_and_unchanged_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"x.gff3"
            f.write_text("c\tt\tgene\t1\t10\t.\t+\t.\tID=g\n"
                         "c\tt\tCDS\t1\t7\t.\t+\t.\tParent=g\n"
                         "c\tt\tstop_codon\t8\t10\t.\t+\t.\tParent=g\n")
            self.assertIn(("c","+",((0,10),)),sc.read_models(f,{"c":"AATGAAATAA"})[1])

    def test_redundant_stop_does_not_join_existing_segments(self):
        gene={"a":"ATGAAATAA"}
        ivs=((0,3),(3,9))
        self.assertEqual(sc._terminal(gene,"a","+",ivs,[(6,9)],0),ivs)
        self.assertEqual(sc._terminal(gene,"a","+",((0,3),(3,6)),[(6,9)],0),ivs)
        self.assertEqual(sc._terminal({"a":"TTATTTCAT"},"a","-",((3,6),(6,9)),[(0,3)],0),((0,6),(6,9)))

    def test_gtf_declarations_can_follow_coding_records(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"x.gtf"
            f.write_text("".join(f'c\tt\t{k}\t1\t9\t.\t+\t.\tgene_id "g"; transcript_id "t";\n'
                                 for k in ("CDS","transcript")))
            genes,phases,_=sc.read_models(f,{"c":"ATGAAATAA"})
            self.assertEqual(genes[("c","+","g")],set(phases))

    def test_abutting_features_are_not_splice_events(self):
        fragments=("c","+",((0,3),(3,9)))
        whole=("c","+",((0,9),))
        qc=sc.structures({fragments},{whole})
        self.assertEqual(qc["tx"]["tp"],0)
        self.assertEqual(qc["single"]["ref"], 1)
        self.assertEqual(qc["multi"]["ref"], 0)
        self.assertEqual(qc["ic"]["ref"], 0)
        self.assertEqual(qc["intron"]["ref"],0)
        self.assertEqual(sc.introns(((0,3),(3,9),(17,30))), ((9,17),))
