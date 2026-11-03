"""Adversarial quality classification checks for D01–D09.

Does not pretend previous Work outputs are newly regenerated outputs.
"""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from quality_rules import bmi_missing_dependency,bmi_category_missing_dependency
from phase1_prepare import code_mask,basic_status,missing_mask
from derive import parse_clock,duration_bounds,PHQ,derive_variables
from cdc_codebook import parse_codebook
from xpt_audit import read_xpt_independent

class DependencyTests(unittest.TestCase):
    def test_bmi_missing_reason_disjoint_cases(self):
        d=pd.DataFrame({'BMXWT':[np.nan,70.,np.nan,70.], 'BMXHT':[np.nan,np.nan,170.,170.]})
        self.assertEqual(bmi_missing_dependency(d).tolist(),[
            'bmi_uncomputable_weight_and_height_absent',
            'bmi_uncomputable_height_absent',
            'bmi_uncomputable_weight_absent',
            'inputs_present'])

    def test_bmi_category_age_uncertainty_not_claimed_as_fact(self):
        d=pd.DataFrame({'BMXBMI':[np.nan,22.,22.,22.],
                        'RIDAGEYR':[12.,19.,19.,18.],
                        'RIDEXAGM':[150.,np.nan,235.,np.nan]})
        self.assertEqual(bmi_category_missing_dependency(d).tolist(),[
            'pediatric_category_unavailable_bmi_absent',
            'possible_age20_at_exam_screening19',
            'undetermined', 'undetermined'])

    def test_real_body_measure_missingness_explained_by_input_absence(self):
        d=pd.read_csv(ROOT/'data/processed/delivery_20261103/nhanes_prepared_all.csv.gz')
        eligible=d.in_BMX_L & d.BMXBMI.isna() & d.RIDAGEYR.ge(2) & d.RIDSTATR.eq(2) & d.BMDSTATS.ne(4)
        reasons=bmi_missing_dependency(d).loc[eligible].value_counts().to_dict()
        self.assertEqual(int(eligible.sum()),74)
        self.assertEqual(reasons,{
            'bmi_uncomputable_height_absent':37,
            'bmi_uncomputable_weight_absent':28,
            'bmi_uncomputable_weight_and_height_absent':9})
                                                                            
        original=pd.read_csv(ROOT/'reports/phase1/preparation/delivery_20261103/merged_quality.csv')
        baseline=original[(original.file=='BMX_L')&(original.variable=='BMXBMI')&
                          (original.universe=='in_scope')&(original.state=='unexplained_blank')]
        self.assertEqual(int(baseline.n.iloc[0]),74)

    def test_real_pediatric_missingness_caveat(self):
        d=pd.read_csv(ROOT/'data/processed/delivery_20261103/nhanes_prepared_all.csv.gz')
        eligible=d.in_BMX_L & d.BMDBMIC.isna() & d.RIDAGEYR.between(2,19) & d.RIDSTATR.eq(2) & d.BMDSTATS.ne(4)
        reasons=bmi_category_missing_dependency(d).loc[eligible].value_counts().to_dict()
        self.assertEqual(int(eligible.sum()),34)
        self.assertEqual(reasons,{'pediatric_category_unavailable_bmi_absent':25,
                                  'possible_age20_at_exam_screening19':9})

class DocumentedCodeTests(unittest.TestCase):
    def test_categorical_code_7_is_not_universally_refusal(self):
        b=parse_codebook(ROOT/'docs/cdc/OCQ_L.htm')
        x=pd.Series([7.,77.,99.,np.nan])
        self.assertEqual(basic_status(x,b['OCQ383']).tolist(),['valid','refused','dont_know','missing'])
        x=pd.Series([7.,9.,0.,np.nan])
        b2=parse_codebook(ROOT/'docs/cdc/DPQ_L.htm')
        self.assertEqual(basic_status(x,b2['DPQ010']).tolist(),['refused','dont_know','valid','missing'])

    def test_special_sleep_duration_categories_not_exact_measurements(self):
        self.assertEqual(duration_bounds(2)[2],'low_censored')
        self.assertEqual(duration_bounds(14)[2],'high_censored')
        for value in [3.,3.5,5.,13.5]:self.assertEqual(duration_bounds(value)[2],'rounded')

    def test_codebook_category_is_a_partition_of_all_source_rows(self):
        for name in ('DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L'):
            with self.subTest(file=name):
                d,_,_=read_xpt_independent(ROOT/'data/raw'/f'{name}.xpt',expected_member=name)
                b=parse_codebook(ROOT/'docs/cdc'/f'{name}.htm')
                for c,spec in b.items():
                    if c not in d or not spec['frequencies']:continue
                    x=pd.Series(d[c]);hit=pd.Series(0,index=x.index)
                    for row in spec['frequencies']:
                        m=code_mask(x,row)
                        self.assertEqual(int(m.sum()),int(row['count']),msg=f'{name}.{c}: {row}')
                        hit+=m.astype(int)
                    self.assertTrue(hit.eq(1).all(),msg=f'{name}.{c}: not an exact partition')

    def test_proposed_overlapping_codes_are_detectable(self):
        x=pd.Series([0.,1.,np.nan]);rules=[{'code':'0','description':'zero'},
                                        {'code':'0 to 1','description':'range'},
                                        {'code':'.','description':'Missing'}]
        hits=sum((code_mask(x,row).astype(int) for row in rules),pd.Series(0,index=x.index))
        self.assertEqual(hits.tolist(),[2,1,1])
        self.assertFalse(hits.eq(1).all())

    def test_hour_clock_missing_and_invalid_are_distinct(self):
        self.assertEqual(parse_clock('00:00'),(0,'valid'))
        self.assertEqual(parse_clock('77777')[1],'refused')
        self.assertEqual(parse_clock('99999')[1],'dont_know')
        self.assertEqual(parse_clock('24:00')[1],'invalid')
        self.assertTrue(missing_mask(pd.Series(['',None,'00:00'])).tolist()[0:2]==[True,True])

    def test_phq_7_and_9_are_not_symptom_scores(self):
        input=pd.DataFrame({c:[0.,3.,7.,9.] for c in PHQ})
        for c in ['SLQ300','SLQ310','SLQ320','SLQ330']:input[c]=['23:00']*4
        for c in ['SLD012','SLD013']:input[c]=[8.]*4
        input['OCD150']=[1.]*4; input['INDFMPIR']=[0.]*4
        d=derive_variables(input)
        self.assertEqual(d.phq9.iloc[0],0.)
        self.assertEqual(d.phq9.iloc[1],27.)
        self.assertTrue(d.phq9.iloc[2:].isna().all())

if __name__=='__main__':unittest.main()
