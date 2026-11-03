"""B04--B07: independent source semantics, sample eligibility and identifier tests."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cdc_codebook import parse_codebook
from structure_audit import (SEMANTICS, semantic_row, verify_semantic_registry,
                             identifier_metrics, file_scope_metrics, nominal_file_scope)
from xpt_audit import read_xpt_independent


class B04Semantics(unittest.TestCase):
    def test_all_core_variables_in_official_archived_codebooks(self):
        for f in ['DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L']:
            with self.subTest(f=f):
                book = parse_codebook(ROOT / 'docs/cdc' / (f+'.htm'))
                cols = list(read_xpt_independent(ROOT / 'data/raw' / (f+'.xpt'), expected_member=f)[0])
                self.assertTrue(verify_semantic_registry(f,cols,book)['ok'])

    def test_missing_core_column_rejected(self):
        book = parse_codebook(ROOT/'docs/cdc/DEMO_L.htm')
        cols = [c for c in book if c != 'RIDAGEYR']
        self.assertFalse(verify_semantic_registry('DEMO_L',cols,book)['ok'])

    def test_missing_semantic_text_rejected(self):
        book = parse_codebook(ROOT/'docs/cdc/DPQ_L.htm')
        book['DPQ030']['info']['English Text'] = ''
        self.assertFalse(verify_semantic_registry('DPQ_L',list(book),book)['ok'])

    def test_nominal_codes_not_continuous(self):
        for f,c in [('DEMO_L','RIAGENDR'),('DEMO_L','SDMVSTRA'),
                    ('DEMO_L','SDMVPSU'),('OCQ_L','OCD150')]:
            self.assertEqual(semantic_row(f,c)['measurement_scale'],'nominal')

    def test_circular_clock_and_tailcoded_duration_differ(self):
        self.assertEqual(semantic_row('SLQ_L','SLQ300')['measurement_scale'],'circular_time')
        self.assertEqual(semantic_row('SLQ_L','SLD012')['measurement_scale'],
                         'quantitative_with_interval_codes')

    def test_nine_ordinal_phq_items_and_separate_followup(self):
        for n in range(10,100,10):
            r = semantic_row('DPQ_L', f'DPQ{n:03d}')
            self.assertEqual(r['measurement_scale'],'ordinal')
            self.assertEqual(r['analysis_role'],'phq9_item')
        self.assertEqual(semantic_row('DPQ_L','DPQ100')['analysis_role'],
                         'followup_quality_only')

    def test_age_topcode_and_income_special_values_not_hidden(self):
        self.assertIn('80 or older',semantic_row('DEMO_L','RIDAGEYR')['interpretation_caveat'])
        self.assertIn('zero valid',semantic_row('DEMO_L','INDFMPIR')['interpretation_caveat'])

    def test_unselected_columns_not_assigned_invented_scale(self):
        r = semantic_row('DEMO_L','RIDRETH1')
        self.assertFalse(r['core'])
        self.assertEqual(r['measurement_scale'],'not_assigned_noncore')


class B05Eligibility(unittest.TestCase):
    def setUp(self):
        self.demo = pd.DataFrame({'SEQN':[1.,2.,3.,4.,5.,6.],
                                  'RIDAGEYR':[15.,16.,17.,18.,80.,5.],
                                  'RIDSTATR':[2.,1.,2.,2.,1.,2.]})

    def test_eligible_scope_age_and_mec_status(self):
        self.assertEqual(nominal_file_scope(self.demo,'SLQ_L').tolist(),
                         [False,True,True,True,True,False])
        self.assertEqual(nominal_file_scope(self.demo,'DPQ_L').tolist(),
                         [False,False,False,True,False,False])
        self.assertEqual(nominal_file_scope(self.demo,'BMX_L').tolist(),
                         [True,False,True,True,False,True])

    def test_nominal_eligible_person_without_record_not_fatal(self):
        component = pd.DataFrame({'SEQN':[2.,4.]})
        r=file_scope_metrics(self.demo,component,'SLQ_L')
        self.assertEqual(r['nominal_eligible_n'],4)
        self.assertEqual(r['eligible_without_component_n'],2)
        self.assertEqual(r['component_outside_nominal_scope_n'],0)

    def test_outside_nominal_scope_detected(self):
        bad = pd.DataFrame({'SEQN':[3.,4.]})
        r=file_scope_metrics(self.demo,bad,'DPQ_L')
        self.assertEqual(r['component_outside_nominal_scope_n'],1)

    def test_nonde_mo_orphan_detected(self):
        r=file_scope_metrics(self.demo,pd.DataFrame({'SEQN':[2.,99.]}),'SLQ_L')
        self.assertEqual(r['component_not_in_DEMO_n'],1)

    def test_actual_file_coverage_not_forced_to_synthetic_counts(self):
        demo = pd.DataFrame(read_xpt_independent(ROOT/'data/raw/DEMO_L.xpt',expected_member='DEMO_L')[0])
        for f in ['DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L']:
            with self.subTest(f=f):
                comp = pd.DataFrame(read_xpt_independent(ROOT/'data/raw'/(f+'.xpt'),expected_member=f)[0])
                r=file_scope_metrics(demo,comp,f)
                self.assertEqual(r['component_outside_nominal_scope_n'],0)
                self.assertEqual(r['component_not_in_DEMO_n'],0)
                self.assertEqual(r['released_component_n'],len(comp))


class B06B07IdentifiersAndDuplicates(unittest.TestCase):
    def test_valid_and_duplicate_equal_answers_not_duplicate_person(self):
        d=pd.DataFrame({'SEQN':[1.,2.,3.],'DPQ010':[0,0,0]})
        r=identifier_metrics(d)
        self.assertTrue(r['valid'])
        self.assertEqual(r['duplicate_key_excess'],0)
        self.assertEqual(r['exact_duplicate_excess'],0)
        self.assertEqual(r['equal_payload_excess'],2)

    def test_duplicate_separate_person_rows_are_rejected(self):
        d=pd.DataFrame({'SEQN':[1.,1.,2.],'DPQ010':[0,1,0]})
        r=identifier_metrics(d)
        self.assertFalse(r['valid'])
        self.assertEqual(r['duplicate_key_excess'],1)
        self.assertEqual(r['exact_duplicate_excess'],0)

    def test_exact_duplicate_row_reported_separately(self):
        d=pd.DataFrame({'SEQN':[1.,1.,2.],'DPQ010':[0,0,2]})
        r=identifier_metrics(d)
        self.assertEqual(r['duplicate_key_excess'],1)
        self.assertEqual(r['exact_duplicate_excess'],1)

    def test_invalid_id_classes_distinct(self):
        d=pd.DataFrame({'SEQN':[np.nan,0.,-3.,1.5,np.inf,2.]})
        r=identifier_metrics(d)
        self.assertFalse(r['valid'])
        self.assertEqual((r['missing'],r['nonpositive'],r['fractional'],r['infinite']),
                         (1,2,1,1))

    def test_string_ids_are_wrong_type(self):
        r=identifier_metrics(pd.DataFrame({'SEQN':['1','2']}))
        self.assertFalse(r['valid'])
        self.assertEqual(r['wrong_type'],2)

    def test_missing_key_column_is_error(self):
        r=identifier_metrics(pd.DataFrame({'value':[1,2]}))
        self.assertFalse(r['valid'])
        self.assertEqual(r['missing_key_column'],1)

    def test_imprecise_large_integral_id_detected(self):
        r=identifier_metrics(pd.DataFrame({'SEQN':[1.,float(2**53+2)]}))
        self.assertFalse(r['valid'])
        self.assertEqual(r['imprecise_integer'],1)

    def test_real_files_unique_and_fullrow_distinct(self):
        for f in ['DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L']:
            with self.subTest(f=f):
                d = pd.DataFrame(read_xpt_independent(ROOT/'data/raw'/(f+'.xpt'), expected_member=f)[0])
                r=identifier_metrics(d)
                self.assertTrue(r['valid'])
                self.assertEqual(r['exact_duplicate_excess'],0)
                self.assertEqual(r['usable_unique'],len(d))


if __name__ == '__main__':
    unittest.main()
