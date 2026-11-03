"""E01-E10: independent numerical truth and adversarial perturbations."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from derive import PHQ, CLOCKS, derive_variables, duration_bounds, parse_clock, signed_circular_hours
from derived_integrity import validate_derived_outputs


def synthetic(n=1):
    a = pd.DataFrame({k: [0.] * n for k in PHQ})
    a['SLQ300']=['23:00']*n; a['SLQ310']=['07:00']*n
    a['SLQ320']=['01:00']*n; a['SLQ330']=['09:30']*n
    a['SLD012']=[8.]*n; a['SLD013']=[8.5]*n
    a['OCD150']=[1.]*n; a['INDFMPIR']=[1.]*n
    return a


class DerivedTests(unittest.TestCase):
    def assert_integrity(self, d):
        failures=[x for x in validate_derived_outputs(d) if not x['ok']]
        self.assertEqual(failures, [])

    def test_e01_e02_phq_complete_only_all_9(self):
        d=derive_variables(synthetic(2))
        self.assertEqual(d.phq9.tolist(),[0,0]);self.assertEqual(d.phq9_n_valid.tolist(),[9,9])
        a=synthetic(3);a.loc[0,'DPQ030']=9.;a.loc[1,'DPQ090']=7.;a.loc[2,PHQ]=3.
        d=derive_variables(a)
        self.assertTrue(np.isnan(d.at[0,'phq9']))
        self.assertEqual(d.at[0,'phq_no_sleep8'],0.)
        self.assertTrue(np.isnan(d.at[1,'phq_no_sleep8']))
        self.assertEqual(d.at[2,'phq9'],27)
        self.assert_integrity(d)

    def test_e03_sleep_excluded_is_not_standard_phq8(self):
        a=synthetic();a['DPQ030']=3.;a['DPQ090']=1.
        d=derive_variables(a)
        self.assertEqual(d.at[0,'phq9'],4.);self.assertEqual(d.at[0,'phq_no_sleep8'],1.)
        self.assert_integrity(d)

    def test_e04_midnight_and_special_values(self):
        self.assertEqual(parse_clock('00:00'),(0,'valid'))
        self.assertEqual(parse_clock('77777')[1],'refused')
        self.assertEqual(parse_clock('99999')[1],'dont_know')
        self.assertEqual(parse_clock('24:00')[1],'invalid')
        self.assertEqual(parse_clock('12:60')[1],'invalid')

    def test_e05_forward_duration_midpoint_at_midnight(self):
        d=derive_variables(synthetic())
        self.assertEqual(d.at[0,'work_duration_clock_h'],8.)
        self.assertEqual(d.at[0,'work_midpoint_h'],3.)
        self.assertEqual(d.at[0,'free_midpoint_h'],5.25)
        self.assert_integrity(d)

    def test_e06_rounded_code_and_interval_not_exact(self):
        self.assertEqual(duration_bounds(2)[2],'low_censored')
        self.assertEqual(duration_bounds(14)[2],'high_censored')
        a=synthetic();a.loc[0,'SLD013']=14.
        d=derive_variables(a)
        self.assertTrue(np.isnan(d.at[0,'free_duration_released_h']))
        self.assertEqual(d.at[0,'free_duration_clock_h'],8.5)
        self.assert_integrity(d)

    def test_e07_signed_length_difference(self):
        d=derive_variables(synthetic())
        self.assertEqual(d.at[0,'duration_diff_clock_h'],.5)
        self.assertEqual(d.at[0,'duration_diff_released_h'],.5)
        self.assert_integrity(d)

    def test_e08_shortest_midpoint_shift(self):
        a=synthetic(2)
        a.loc[1,CLOCKS]=['08:00','16:00','20:00','04:00']
        d=derive_variables(a)
        self.assertEqual(d.midpoint_diff_signed_h.tolist(),[2.25,-12.])
        self.assertTrue(d.at[1,'midpoint_antipodal'])
        self.assert_integrity(d)

    def test_e09_onset_signed_wrapped_and_12h_tie(self):
        a=synthetic(3)
        a.loc[1,CLOCKS]=['00:30','08:30','23:30','07:30']
        a.loc[2,CLOCKS]=['08:00','16:00','20:00','04:00']
        d=derive_variables(a)
        self.assertEqual(d.onset_diff_signed_h.tolist(),[2.,-1.,-12.])
        self.assertTrue(d.at[2,'onset_antipodal'])
        self.assertEqual(d.at[1,'onset_diff_abs_h'],1.)
        self.assert_integrity(d)

    def test_e10_integer_time_identity_all_cases(self):
        a=synthetic(4)
        a.loc[1,CLOCKS]=['23:55','08:10','00:25','08:05']
        a.loc[2,CLOCKS]=['14:00','22:00','02:00','12:30']
        a.loc[3,CLOCKS]=['08:00','16:00','20:00','04:00']
        d=derive_variables(a)
        self.assert_integrity(d)

    def test_e09_onset_calculated_even_if_wake_is_missing(self):
        a=synthetic()
        a.loc[0,'SLQ330']='99999'
        d=derive_variables(a)
        self.assertEqual(d.at[0,'onset_diff_signed_h'],2.)
        self.assertTrue(np.isnan(d.at[0,'midpoint_diff_signed_h']))
        self.assert_integrity(d)

    def test_e05_adversarial_invalid_clock_nonmissing_duration_rejected(self):
        a=synthetic();a.loc[0,'SLQ310']='77777'
        d=derive_variables(a)
        self.assert_integrity(d)
        d.loc[0,'work_duration_clock_h']=0.
        failures={x['name'] for x in validate_derived_outputs(d) if not x['ok']}
        self.assertIn('independent_work_duration',failures)

    def test_e10_adversarial_wrong_midpoint_detected(self):
        d=derive_variables(synthetic(2));d.loc[1,'midpoint_diff_signed_h']+=1.
        failures={x['name'] for x in validate_derived_outputs(d) if not x['ok']}
        self.assertIn('independent_midpoint_difference',failures)
        self.assertIn('derived_circular_identity',failures)

    def test_e01_adversarial_wrong_phq_detected(self):
        d=derive_variables(synthetic());d.loc[0,'phq9']=7
        failures={x['name'] for x in validate_derived_outputs(d) if not x['ok']}
        self.assertIn('independent_PHQ9_sum',failures)

    def test_e09_adversarial_wrong_onset_detected(self):
        d=derive_variables(synthetic());d.loc[0,'onset_diff_signed_h']=4
        failures={x['name'] for x in validate_derived_outputs(d) if not x['ok']}
        self.assertIn('independent_onset_difference',failures)

    def test_real_prepared_files_independent_reference(self):
        p=ROOT/'data/processed/delivery_20261103/nhanes_prepared_all.csv.gz'
        if not p.exists():self.skipTest('Archive of original Work release not present')
        old=pd.read_csv(p,keep_default_na=False,na_values=['NA'])
        new=derive_variables(old[PHQ+CLOCKS+['SLD012','SLD013','OCD150','INDFMPIR']])
        self.assert_integrity(new)
        for c in ['phq9','phq_no_sleep8','duration_diff_clock_h','midpoint_diff_signed_h']:
            np.testing.assert_allclose(new[c],old[c],rtol=0,atol=1e-10,equal_nan=True)
        main=old.sample_main
        self.assertEqual(int(main.sum()),5340)
        self.assertEqual(int((main & (old.work_duration_clock_extreme | old.free_duration_clock_extreme)).sum()),15)
        self.assertEqual(int((main & old.midpoint_antipodal).sum()),2)
        self.assertEqual(int((main & old.sample_sensitivity_typical_sleep).sum()),5323)

if __name__=='__main__':unittest.main()
