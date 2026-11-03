from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from phase1_describe import FLAGS, build_tables, summary, weighted_pair


def close(a, b, places=9):
    if pd.isna(a) and pd.isna(b):
        return True
    return math.isclose(float(a), float(b), rel_tol=10 ** (-places), abs_tol=10 ** (-places))


def type7(seq, p):
    a = sorted(float(v) for v in seq)
    if not a:
        return math.nan
    pos = (len(a) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


class DEBoundaryTests(unittest.TestCase):
    def test_e02_misaligned_values_weights_rejected(self):
        x = pd.Series([1., 100.], index=[11, 22])
        w = pd.Series([1., 9.], index=[22, 11])
        with self.assertRaisesRegex(ValueError, 'Misaligned'):
            weighted_pair(x, w)

    def test_e02_misaligned_ids_rejected(self):
        x = pd.Series([1., 100.], index=[11, 22])
        w = pd.Series([1., 9.], index=[11, 22])
        ids = pd.Series([111, 222], index=[22, 11])
        with self.assertRaisesRegex(ValueError, 'Misaligned'):
            weighted_pair(x, w, ids)

    def test_e02_aligned_labeled_inputs_preserve_math(self):
        index = [22, 11]
        x = pd.Series([1., 100.], index=index)
        w = pd.Series([9., 1.], index=index)
        ids = pd.Series([222, 111], index=index)
        pair = weighted_pair(x, w, ids)
        self.assertTrue(close(pair['weighted'], 10.9))
        self.assertEqual(pair['n'], 2)

    def test_e02_shared_complete_case_mask(self):
        p = weighted_pair([1., 500., 5., math.nan, 99.], [2., 0., 3., 1., math.inf])
        self.assertEqual((p['n'], p['n_excluded'], p['n_invalid_weight_with_valid_value'], p['n_invalid_or_missing_value']), (2, 3, 2, 1))
        self.assertTrue(close(p['unweighted'], 3))
        self.assertTrue(close(p['weighted'], 3.4))

    def test_d05_empty_singleton_and_all_missing(self):
        empty = summary([])
        one = summary([5.])
        missing = summary([math.nan, math.nan])
        self.assertEqual((empty['n_total'], empty['n_valid'], empty['n_missing']), (0, 0, 0))
        self.assertTrue(math.isnan(empty['mean']))
        self.assertTrue(math.isnan(one['sample_sd']))
        self.assertEqual((missing['n_valid'], missing['n_missing']), (0, 2))
        self.assertTrue(math.isnan(missing['median']))
        pair = weighted_pair([math.nan], [10.])
        self.assertEqual((pair['n'], pair['sum_weights']), (0, 0))
        self.assertTrue(math.isnan(pair['weighted']))

    def test_d03_d05_synthetic_group_missing_and_empty(self):
        tiny = pd.DataFrame(dict(SEQN=[1, 2, 3], RIAGENDR=[1, 2, 1], RIDAGEYR=[18, 40, 80],
                                 WTMEC2YR=[1., 2., 3.], phq9=[1., math.nan, 4.],
                                 duration_diff_clock_h=[0., 1., 2.], midpoint_diff_signed_h=[0., 1., 2.],
                                 midpoint_diff_abs_h=[0., 1., 2.], work_duration_clock_h=[7., 8., 9.],
                                 free_duration_clock_h=[7., 9., 11.], BMXBMI=[20., 30., 40.]))
        for flag in FLAGS:
            tiny[flag] = False
        samples = {key: tiny for key in ('all_prepared', 'adult18', 'sample_main', 'sample_auxiliary_bmi_adult',
                                         'sample_sensitivity_nonantipodal', 'sample_sensitivity_no_clock_extremes',
                                         'sample_sensitivity_typical_sleep')}
        group = build_tables(samples)['grouped_summary.csv']
        female = group.loc[(group['group_variable'] == 'RIAGENDR') & (group['group'] == 'Female (code 2)')
                           & (group['variable'] == 'phq9')].iloc[0]
        self.assertEqual((female.n_persons, female.n_valid, female.n_missing, female.n_weighted), (1, 0, 1, 0))
        self.assertTrue(math.isnan(female['mean']))
        self.assertTrue(math.isnan(female.weighted_mean))
        empty = group.loc[(group['group_variable'] == 'age_group') & (group['group'] == '60-79')
                          & (group['variable'] == 'phq9')].iloc[0]
        self.assertEqual((empty.n_persons, empty.n_valid, empty.n_missing, empty.n_weighted), (0, 0, 0, 0))
        self.assertTrue(math.isnan(empty['mean']))
        self.assertTrue(math.isnan(empty.weighted_mean))

    def test_e04_three_person_unequal_weight_proportion(self):
        pair = weighted_pair([1., 0., 1.], [1., 3., 2.])
        self.assertTrue(close(pair['unweighted'], 2 / 3))
        self.assertTrue(close(pair['weighted'], .5))
        self.assertTrue(close(pair['weighted_minus_unweighted'], -.16666666666666666))

    def test_e05_all_invalid_weights(self):
        pair = weighted_pair([2., 3., 4., 5.], [0., -1., math.nan, math.inf])
        self.assertEqual((pair['n'], pair['n_excluded'], pair['n_invalid_weight_with_valid_value']), (0, 4, 4))
        self.assertTrue(math.isnan(pair['weighted']))
        self.assertTrue(math.isnan(pair['unweighted']))

    def test_e06_equal_weights_scale_invariance_dominant_weight(self):
        equal = weighted_pair([0., 1., 9.], [4., 4., 4.])
        normal = weighted_pair([0., 1., 9.], [1., 3., 2.])
        scaled = weighted_pair([0., 1., 9.], [100., 300., 200.])
        dominant = weighted_pair([1., 10.], [1e-100, 1e100])
        self.assertTrue(close(equal['unweighted'], equal['weighted']))
        self.assertTrue(close(normal['weighted'], scaled['weighted']))
        self.assertTrue(close(dominant['weighted'], 10))

    def test_e05_overflow_rejected(self):
        with np.errstate(over='ignore'), self.assertRaises(ValueError):
            weighted_pair([1., 2.], [1e308, 1e308])


class DERealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pointer = json.loads((ROOT / 'reports/phase1/preparation/latest.json').read_text(encoding='utf-8-sig'))
        cls.all = pd.read_csv(ROOT / Path(pointer['processed'].replace('\\', '/')) / 'nhanes_prepared_all.csv.gz', float_precision='round_trip', keep_default_na=False, na_values=['NA'])
        cls.main = cls.all.loc[cls.all.sample_main].copy()
        run_id = os.environ.get('NHANES_PART2_TEST_RUN_ID')
        if run_id:
            cls.report = ROOT / 'reports/phase1/descriptive' / run_id
        else:
            descriptive = json.loads((ROOT / 'reports/phase1/descriptive/latest.json').read_text(encoding='utf-8-sig'))
            cls.report = ROOT / Path(descriptive['report'].replace('\\', '/'))
        cls.group = pd.read_csv(cls.report / 'grouped_summary.csv')
        cls.weighted = pd.read_csv(cls.report / 'weighted_comparison.csv')

    def test_d01_group_definitions_and_variables(self):
        self.assertEqual(set(self.group.group_variable), {'RIAGENDR', 'age_group'})
        self.assertEqual(set(self.group.variable), {'phq9', 'duration_diff_clock_h', 'midpoint_diff_signed_h', 'midpoint_diff_abs_h'})
        self.assertEqual(set(self.group.loc[self.group.group_variable == 'age_group', 'group']), {'18-39', '40-59', '60-79', '80+'})
        self.assertEqual(set(self.group.loc[self.group.group_variable == 'RIAGENDR', 'group']), {'Male (code 1)', 'Female (code 2)'})
        self.assertEqual(len(self.group), 24)

    def test_d02_groups_partition_main_and_boundary(self):
        data = self.main
        age = data.RIDAGEYR.to_numpy()
        counts = [int(((age >= a) & (age < b)).sum()) for a, b in [(18, 40), (40, 60), (60, 80), (80, 81)]]
        self.assertEqual(sum(counts), len(data))
        self.assertEqual([int((data.RIAGENDR == code).sum()) for code in (1, 2)], [2429, 2911])
        self.assertEqual(sum(int((data.RIAGENDR == code).sum()) for code in (1, 2)), len(data))
        self.assertEqual(counts, [1560, 1446, 2094, 240])
        self.assertTrue((data.loc[data.RIDAGEYR == 80, 'RIDAGEYR'] == 80).all())

    def test_d03_group_n_valid_n_missing_individual(self):
        for row in self.group.itertuples():
            self.assertEqual(row.n_persons, row.n_total)
            self.assertEqual(row.n_total, row.n_valid + row.n_missing)
            self.assertEqual(row.denominator_sample, len(self.main))
            self.assertEqual(row.n_weighted, row.n_valid)
            self.assertEqual(row.n_missing, 0)

    def test_d04_all_group_statistics_recalculated_without_program_helpers(self):
        data = self.main
        for row in self.group.itertuples():
            if row.group_variable == 'RIAGENDR':
                code = 1 if row.group == 'Male (code 1)' else 2
                d = data.loc[data.RIAGENDR == code]
            else:
                a, b = {'18-39': (18,40), '40-59': (40,60), '60-79': (60,80), '80+': (80,81)}[row.group]
                d = data.loc[(data.RIDAGEYR >= a) & (data.RIDAGEYR < b)]
            seq = d[row.variable].dropna().tolist()
            weight = d.WTMEC2YR.tolist()
            self.assertEqual(row.n_persons, len(d))
            self.assertEqual(row.n_valid, len(seq))
            self.assertTrue(close(row.mean, math.fsum(seq) / len(seq)))
            self.assertTrue(close(row.median, statistics.median(seq)))
            self.assertTrue(close(row.sample_sd, statistics.stdev(seq)))
            self.assertTrue(close(row.q1, type7(seq, .25)))
            self.assertTrue(close(row.q3, type7(seq, .75)))
            self.assertTrue(close(row.iqr, type7(seq, .75) - type7(seq, .25)))
            self.assertTrue(close(row.sum_weights, math.fsum(weight)))
            self.assertTrue(close(row.weighted_mean, math.fsum(v*w for v,w in zip(seq, weight)) / math.fsum(weight)))
            ids = sorted(int(x) for x in d.SEQN.tolist())
            digest = hashlib.sha256('\n'.join(map(str, ids)).encode('utf-8')).hexdigest()
            self.assertEqual(row.same_people_sha256, digest)

    def test_e01_weights_valid_in_all_exported_rows(self):
        self.assertEqual(set(self.weighted.weight_variable), {'WTMEC2YR'})
        self.assertTrue(np.isfinite(self.main.WTMEC2YR).all())
        self.assertTrue((self.main.WTMEC2YR > 0).all())
        self.assertEqual(set(self.weighted.variance_estimation), {'none'})

    def test_e03_e07_every_weighted_table_row_independently(self):
        for row in self.weighted.itertuples():
            if row.sample == 'sample_main':
                d = self.main
            else:
                d = self.all.loc[self.all.sample_auxiliary_bmi_adult]
            if row.estimand == 'proportion':
                code = 1 if row.category == 'Male (code 1)' else 2
                value = d.RIAGENDR.eq(code).astype(float).to_numpy()
            else:
                value = d[row.variable].to_numpy(dtype=float)
            weight = d.WTMEC2YR.to_numpy(dtype=float)
            keep = np.isfinite(value) & np.isfinite(weight) & (weight > 0)
            selected = d.loc[keep]
            xs = value[keep]
            ws = weight[keep]
            self.assertEqual(row.n_total, len(d))
            self.assertEqual(row.n, len(selected))
            self.assertEqual(row.n_excluded, len(d) - len(selected))
            self.assertEqual(row.denominator_unweighted, len(selected))
            self.assertTrue(close(row.numerator_unweighted, math.fsum(xs)))
            self.assertTrue(close(row.numerator_weighted, math.fsum(float(v)*float(w) for v,w in zip(xs,ws))))
            self.assertTrue(close(row.sum_weights, math.fsum(ws)))
            self.assertTrue(close(row.unweighted, math.fsum(xs) / len(xs)))
            self.assertTrue(close(row.weighted, math.fsum(float(v)*float(w) for v,w in zip(xs,ws)) / math.fsum(ws)))
            self.assertTrue(close(row.weighted_minus_unweighted, row.weighted-row.unweighted))
            ids = sorted(int(x) for x in selected.SEQN.tolist())
            self.assertEqual(row.same_people_sha256, hashlib.sha256('\n'.join(map(str,ids)).encode('utf-8')).hexdigest())

    def test_e04_sex_proportions_exhaustive(self):
        rows = self.weighted.loc[(self.weighted.estimand == 'proportion') & (self.weighted.variable == 'RIAGENDR')]
        self.assertEqual(len(rows), 2)
        self.assertTrue(close(rows.unweighted.sum(), 1))
        self.assertTrue(close(rows.weighted.sum(), 1))
        self.assertEqual(set(rows.n), {len(self.main)})
        self.assertTrue(all(0 <= x <= 1 for x in rows.weighted))

    def test_e07_group_means_reconcile_to_main(self):
        for variable in ('phq9', 'duration_diff_clock_h', 'midpoint_diff_signed_h', 'midpoint_diff_abs_h'):
            total = self.weighted.loc[(self.weighted.variable == variable) & (self.weighted['sample'] == 'sample_main')].iloc[0]
            for group_variable in ('RIAGENDR','age_group'):
                t = self.group.loc[(self.group.variable == variable) & (self.group.group_variable == group_variable)]
                self.assertEqual(int(t.n_persons.sum()), len(self.main))
                self.assertTrue(close(t.sum_weights.sum(), total.sum_weights))
                self.assertTrue(close(sum(float(r.mean)*int(r.n_persons) for r in t.itertuples())/len(self.main), total.unweighted))
                self.assertTrue(close(sum(float(r.weighted_mean)*float(r.sum_weights) for r in t.itertuples())/float(t.sum_weights.sum()), total.weighted))

    def test_d06_e08_methods_limit_claims(self):
        methods = (self.report / 'methods.md').read_text(encoding='utf-8')
        interpretation = (self.report / 'interpretation_FA.md').read_text(encoding='utf-8')
        for fragment in ('SDMVSTRA', 'SDMVPSU', 'complete cases', 'descriptive point', 'SE', 'CI'):
            self.assertIn(fragment, methods)
        self.assertIn('مقطعی', interpretation)
        self.assertIn('صرفاً توصیفی', interpretation)


if __name__ == '__main__':
    unittest.main()
