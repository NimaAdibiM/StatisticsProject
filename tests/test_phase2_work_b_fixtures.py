"""Manual, enumerable fixtures and publication failure tests for Work B."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phase2.work_b_inputs import B_ROOT, validate_bmi_member
from phase2.work_b_stats import (bmi_results,count_models,covariance,histogram,moments,
                                 partition,phq_results,qq_data,tukey)
from phase2.work_b import run, publish_pdf


class CountTests(TestCase):
    def test_exact_enum_hypergeom_and_binomial(self):
        b,h,m=count_models(6,2,2)
        outcomes=[sum(k<2 for k in pair) for pair in combinations(range(6),2)]
        self.assertEqual(len(outcomes),15)
        np.testing.assert_allclose(h,[6/15,8/15,1/15],atol=1e-14)
        np.testing.assert_allclose(h,[outcomes.count(k)/15 for k in range(3)],atol=1e-14)
        np.testing.assert_allclose(b,[4/9,4/9,1/9],atol=1e-14)
        self.assertAlmostEqual(m["theoretical_mean"],2/3)
        self.assertAlmostEqual(m["binomial_variance"],4/9)
        self.assertAlmostEqual(m["finite_population_correction"],4/5)
        self.assertAlmostEqual(m["hypergeom_variance"],16/45)
        self.assertAlmostEqual(h.sum(),1)
        self.assertAlmostEqual(b.sum(),1)

    def test_count_degenerate_support(self):
        for M,index in ((0,0),(6,2)):
            b,h,_=count_models(6,M,2)
            self.assertEqual(list(b).count(1),1)
            self.assertEqual(list(h).count(1),1)
            self.assertEqual((b[index],h[index]),(1,1))
        with self.assertRaises(ValueError):
            count_models(4,5,2)

    def test_partition_no_duplicates_or_drops(self):
        people=[SimpleNamespace(seqn=i,a=i in (2,5)) for i in (4,2,3,6,5,1)]
        ids,flags,counts=partition(people,2,8)
        self.assertEqual(sorted(ids.ravel().tolist()),[1,2,3,4,5,6])
        self.assertEqual(counts.sum(),2)
        np.testing.assert_array_equal(flags,np.isin(ids,[2,5]))
        np.testing.assert_array_equal(ids,partition(list(reversed(people)),2,8)[0])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            partition([people[0]]*6,2,8)
        with self.assertRaisesRegex(ValueError,"without dropping"):
            partition(people,4,8)


class DomainTests(TestCase):
    def test_bmi_fail_on_bad_flags_na_or_invalid_weight(self):
        row={"SEQN":"1","sample_auxiliary_bmi_adult":"True","BMXBMI":"21.5","WTMEC2YR":"1"}
        self.assertEqual(validate_bmi_member(row,True),(21.5,1))
        self.assertIsNone(validate_bmi_member(row|{"sample_auxiliary_bmi_adult":"False","BMXBMI":"NA"},False))
        for key,raw in (("sample_auxiliary_bmi_adult","TRUEISH"),("sample_auxiliary_bmi_adult","0"),
                        ("sample_auxiliary_bmi_adult","False"),("BMXBMI","NA"),("BMXBMI","0"),
                        ("WTMEC2YR","NA"),("WTMEC2YR","-1"),("WTMEC2YR","0"),("WTMEC2YR","inf")):
            with self.subTest(key=key,value=raw):
                with self.assertRaises(ValueError):
                    validate_bmi_member(row|{key:raw},True)


class NumericTests(TestCase):
    def test_empirical_and_sample_moments(self):
        pmf,m=phq_results(np.array([0,0,6,6]))
        self.assertEqual((len(pmf),pmf[0]["count"],pmf[1]["count"],pmf[27]["count"]),(28,2,0,0))
        self.assertEqual((m["mean_pmf"],m["second_moment_pmf"],m["variance_pmf_n"]),(3,18,9))
        self.assertEqual((m["variance_rows_n"],m["variance_second_moment_n"],m["sample_variance_n_minus_1"]),(9,9,12))
        self.assertEqual(phq_results(np.array([0,0]))[1]["variance_pmf_n"],0)
        for x in (np.array([np.nan]),np.array([1.5]),np.array([28]),np.array([-1])):
            with self.assertRaises(ValueError):
                phq_results(x)

    def test_covariance_positive_negative_and_constant(self):
        x=np.array([0.,1.,2.])
        y=np.array([0.,2.,4.])
        c=covariance(x,y)
        self.assertAlmostEqual(c["empirical_covariance_n"],4/3)
        self.assertAlmostEqual(c["sample_covariance_n_minus_1"],2)
        self.assertAlmostEqual(covariance(x,y[::-1])["empirical_covariance_n"],-4/3)
        self.assertEqual(covariance(np.zeros(3),y)["empirical_covariance_n"],0)
        self.assertIsNone(covariance(np.array([1.]),np.array([2.]))["sample_covariance_n_minus_1"])
        with self.assertRaises(ValueError):
            covariance(np.array([np.nan,1,2]),y)
        with self.assertRaises(ValueError):
            covariance(x,y[:2])

    def test_linear_quantiles_fence_tie_and_bmi_weights(self):
        q1,median,q3,lo,hi=tukey(np.array([1.,4.,5.,6.,9.]))
        self.assertEqual((q1,median,q3,lo,hi),(4,5,6,1,9))
        result=bmi_results([(i,v,1) for i,v in enumerate([1.,4.,5.,6.,9.],1)])
        self.assertEqual(result["outliers"],[])
        self.assertAlmostEqual(result["summary"]["weighted_descriptive"]["mean"],5)
        self.assertAlmostEqual(result["summary"]["variance_n"],6.8)
        self.assertAlmostEqual(moments(np.array([1.,2.,3.]))["central_skewness"],0)
        self.assertIsNone(moments(np.ones(3))["central_skewness"])

    def test_exact_qq_positions_and_histogram_area(self):
        x=np.array([1.,2.,3.])
        qq=qq_data(x,2,3)
        self.assertEqual([r["plotting_position"] for r in qq],[1/6,1/2,5/6])
        self.assertEqual(qq[1]["bmi_theoretical"],2)
        self.assertAlmostEqual(qq[0]["bmi_theoretical"]+qq[-1]["bmi_theoretical"],4)
        self.assertAlmostEqual(qq[0]["z_theoretical"],-.967421566101701)
        for values,expected in ((np.array([1.,2.,3.]),"fd"),(np.array([1.]*9+[10.]),"sturges"),
                                (np.ones(3),"constant")):
            bins,method=histogram(values)
            self.assertTrue(method.startswith(expected))
            self.assertEqual(sum(r["count"] for r in bins),len(values))
            self.assertAlmostEqual(sum(r["density"]*(r["right"]-r["left"]) for r in bins),1)


class FailureTests(TestCase):
    def test_corrupt_baseline_blocks_calculation_and_keeps_latest(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            latest=root/B_ROOT/"latest.json"
            latest.parent.mkdir(parents=True)
            latest.write_bytes(b"old pointer")
            with patch("phase2.work_b.read_samples") as read:
                code,loc=run(root,["fixture"])
            read.assert_not_called()
            self.assertEqual(code,1)
            self.assertEqual(latest.read_bytes(),b"old pointer")
            self.assertEqual(json.loads((loc/"RUN_STATUS.json").read_bytes())["status"],"FAIL")
            self.assertFalse((loc/"RUN_MANIFEST.json").exists())

    def test_final_pdf_rolls_back_if_latest_publication_fails(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/B_ROOT).mkdir(parents=True)
            old=root/"reports/phase2.pdf"
            pointer=root/B_ROOT/"latest.json"
            candidate=root/"candidate.pdf"
            old.write_bytes(b"old pdf")
            pointer.write_bytes(b"old pointer")
            candidate.write_bytes(b"new pdf")
            with patch("phase2.work_b.atomic_latest",side_effect=OSError("fixture")):
                with self.assertRaises(OSError):
                    publish_pdf(root,candidate,{"run_id":"fixture"})
            self.assertEqual(old.read_bytes(),b"old pdf")
            self.assertEqual(pointer.read_bytes(),b"old pointer")


class FigureTests(TestCase):
    def test_plot_labels_and_data_binding(self):
        from phase2.work_b_figures import FIGS, make_figures
        from phase2.work_b_stats import count_results,sleep_results

        people=[SimpleNamespace(seqn=i,phq9=i%16,a=(i%16>=10),
                                duration_signed=(i%5)*.5,midpoint=(i%3)*.75) for i in range(1,41)]
        x=np.array([person.phq9 for person in people],dtype=float)
        pmf,m=phq_results(x)
        _,_,pts=sleep_results(people,x,"fixture")
        result=dict(sampling=count_results(people),bmi=bmi_results([(i,18+i/4,1.)
                             for i in range(1,41)]),phq_moments=m,phq_pmf=pmf,scatter_points=pts)
        seen={}
        def inspect(fig,path):
            ax=fig.axes[0]
            seen[path.name]=[ax.get_xlabel(),ax.get_ylabel(),ax.get_title(),bool(ax.get_legend())]
        with patch("phase2.work_b_figures.save",side_effect=inspect):
            make_figures(Path("."),result)
        self.assertEqual(tuple(seen),FIGS)
        self.assertIn("group of 20",seen[FIGS[0]][0])
        self.assertIn("Number of groups",seen[FIGS[0]][1])
        self.assertTrue(seen[FIGS[0]][3])
        self.assertTrue(all("kg/m²" in seen[f][0] for f in FIGS[1:3]))
        self.assertTrue(all("hours" in seen[f][0] and seen[f][1]=="PHQ-9 score" for f in FIGS[3:5]))
        self.assertEqual(seen[FIGS[5]][1],"Empirical probability")
        self.assertTrue(all(len(v[2])>12 for v in seen.values()))
