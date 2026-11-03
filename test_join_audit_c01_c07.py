"""C01--C07: independent coverage arithmetic, adversarial joins and source-status tests."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from join_audit import pairwise_coverage, component_join_coverage
from structure_audit import file_scope_metrics
from derive import PHQ, CLOCKS, derive_variables, add_sample_flags
from phase1_prepare import Audit, merge_inputs, left_join


def small_sources():
    demo = pd.DataFrame({'SEQN':[3.,1.,4.,2.], 'RIDAGEYR':[17.,25.,45.,35.],
                         'RIDSTATR':[2.,2.,1.,2.], 'WTMEC2YR':[1.,2.,0.,1.],
                         'WTINT2YR':[1.,2.,2.,1.], 'SDMVSTRA':[173.]*4,
                         'SDMVPSU':[1.,1.,2.,2.]})
    slq = pd.DataFrame({'SEQN':[1.,2.,3.], 'SLQ300':['23:00','22:00','21:00']})
    dpq = pd.DataFrame({'SEQN':[1.,2.], 'DPQ010':[np.nan,1.]})
    ocq = pd.DataFrame({'SEQN':[3.,1.], 'OCD150':[4.,1.]})
    bmx = pd.DataFrame({'SEQN':[1.,3.], 'BMXBMI':[23.,25.]})
    return dict(DEMO_L=demo, SLQ_L=slq, DPQ_L=dpq, OCQ_L=ocq, BMX_L=bmx)


class CoverageArithmetic(unittest.TestCase):
    def test_two_denominators_are_not_interchangeable(self):
        row=pairwise_coverage('X','Y',[1,2,3,4],[1,2,8])
        self.assertEqual((row['both'],row['left_only'],row['right_only']),(2,2,1))
        self.assertEqual(row['matched_percent_left'],50.)
        self.assertAlmostEqual(row['matched_percent_right'],200/3)
        self.assertEqual(row['left_only_percent_left'],50.)
        self.assertAlmostEqual(row['right_only_percent_right'],100/3)
        self.assertEqual((row['denominator_left'],row['denominator_right']),(4,3))

    def test_empty_universe_percentage_is_undefined(self):
        row=pairwise_coverage('X','Y',[],[])
        self.assertEqual(row['both'],0)
        self.assertIsNone(row['matched_percent_left'])
        self.assertIsNone(row['matched_percent_right'])

    def test_nominal_scope_denominator_excludes_ineligible(self):
        s=small_sources(); demo=s['DEMO_L']
        component=s['DPQ_L']
        scope=file_scope_metrics(demo,component,'DPQ_L')
        result=component_join_coverage('DPQ_L','main',demo.SEQN,component.SEQN,scope)
        self.assertEqual(result['nominal_eligible_n'],2)
        self.assertEqual(result['eligible_coverage_percent'],100.)
        self.assertEqual(result['matched_percent_base'],50.)
        self.assertEqual(result['matched_percent_component'],100.)
        self.assertEqual(result['base_only_percent_base'],50.)

    def test_wrong_nominal_partition_is_rejected(self):
        s=small_sources()
        scope=file_scope_metrics(s['DEMO_L'],s['DPQ_L'],'DPQ_L')
        scope['eligible_without_component_n']+=1
        with self.assertRaisesRegex(ValueError,'partition'):
            component_join_coverage('DPQ_L','main',s['DEMO_L'].SEQN,s['DPQ_L'].SEQN,scope)


class JoinIntegrity(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.audit=Audit(self.root)

    def test_all_pairs_and_demo_order_reconciled(self):
        data=small_sources()
        merged=merge_inputs(data,self.root,self.audit)
        self.assertEqual(merged.SEQN.tolist(),[3.,1.,4.,2.])
        self.assertEqual(len(merged),len(data['DEMO_L']))
        self.assertEqual(merged.in_DPQ_L.tolist(),[False,True,False,True])
        self.assertTrue(merged['WTMEC2YR'].equals(data['DEMO_L']['WTMEC2YR']))
        j=pd.read_csv(self.root/'joins.csv')
        p=pd.read_csv(self.root/'pairwise_coverage.csv')
        un=pd.read_csv(self.root/'join_unmatched_ids.csv')
        self.assertEqual(len(j),4)
        self.assertEqual(len(p),10)
        self.assertEqual(j.rows_after.tolist(),[4]*4)
        self.assertEqual(j.rows_before.tolist(),[4]*4)
        for _,r in j.iterrows():
            self.assertEqual(r.matched+r.base_only,r.base_n)
            self.assertEqual(r.matched+r.component_only,r.component_n)
            self.assertEqual((un.file.eq(r.file)&un.direction.eq('DEMO_without_component')).sum(),r.base_only)
            self.assertEqual((un.file.eq(r.file)&un.direction.eq('component_without_DEMO')).sum(),r.component_only)
        for _,r in p.iterrows():
            self.assertEqual(r.both+r.left_only,r.left_n)
            self.assertEqual(r.both+r.right_only,r.right_n)
            self.assertAlmostEqual(r.matched_percent_left,100*r.both/r.left_n)
            self.assertAlmostEqual(r.matched_percent_right,100*r.both/r.right_n)

    def test_no_component_record_distinct_from_missing_value(self):
        merged=merge_inputs(small_sources(),self.root,self.audit)
        item_present_missing=merged.loc[merged.SEQN.eq(1.),:].iloc[0]
        absent_file=merged.loc[merged.SEQN.eq(4.),:].iloc[0]
        self.assertTrue(item_present_missing['in_DPQ_L'])
        self.assertTrue(np.isnan(item_present_missing['DPQ010']))
        self.assertFalse(absent_file['in_DPQ_L'])
        self.assertTrue(np.isnan(absent_file['DPQ010']))

    def test_duplicate_component_identifier_fails(self):
        s=small_sources(); s['SLQ_L']=pd.concat([s['SLQ_L'],s['SLQ_L'].iloc[[0]]],ignore_index=True)
        with self.assertRaisesRegex(ValueError,'duplicated SEQN'):
            merge_inputs(s,self.root,self.audit)

    def test_unknown_component_id_fails_with_recorded_control(self):
        s=small_sources(); s['SLQ_L'].loc[0,'SEQN']=990.
        with self.assertRaisesRegex(ValueError,'no_orphan_ids'):
            merge_inputs(s,self.root,self.audit)
        self.assertTrue(any(r['status']=='FAIL' and r['control']=='SLQ_L_no_orphan_ids'
                            for r in self.audit.rows))

    def test_colliding_source_columns_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'overlapping'):
            left_join(pd.DataFrame({'SEQN':[1], 'X':[3]}),
                      pd.DataFrame({'SEQN':[1], 'X':[4]}), 'TEST')

    def test_unmatched_component_cannot_multiply_demo_rows(self):
        base=pd.DataFrame({'SEQN':[1.,2.], 'X':[10,20]})
        right=pd.DataFrame({'SEQN':[1.], 'Y':[7]})
        out=left_join(base,right,'TEST')
        self.assertEqual(len(out),2)
        self.assertEqual(out.SEQN.tolist(),[1.,2.])
        self.assertEqual(out.in_TEST.tolist(),[True,False])


class AuxiliaryIndependence(unittest.TestCase):
    def test_all_auxiliary_fields_do_not_change_primary_analysis(self):
        x=pd.DataFrame({k:[0.] for k in PHQ})
        for c,v in zip(CLOCKS,['23:00','07:00','01:00','09:30']):x[c]=v
        x['SLD012']=8.;x['SLD013']=8.5
        x['RIDAGEYR']=25.;x['RIAGENDR']=1.;x['WTMEC2YR']=1.
        x['SDMVSTRA']=173.;x['SDMVPSU']=1.;x['INDFMPIR']=2.
        x['OCD150']=1.;x['OCQ180']=40.;x['BMXBMI']=23.;x['BMXWT']=65.
        a=add_sample_flags(derive_variables(x))
        b=x.copy()
        for c in ['OCD150','OCQ180','BMXBMI','BMXWT']:b[c]=np.nan
        b=add_sample_flags(derive_variables(b))
        for c in ['sample_main','phq9','work_duration_clock_h',
                  'free_duration_clock_h','duration_diff_clock_h','midpoint_diff_signed_h']:
            with self.subTest(column=c):self.assertTrue(a[c].equals(b[c]))
        self.assertFalse(b.at[0,'sample_sensitivity_employed'])


if __name__=='__main__': unittest.main()
