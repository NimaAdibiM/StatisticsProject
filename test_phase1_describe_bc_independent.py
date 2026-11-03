from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import statistics
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from phase1_describe import age_groups, check_domain, frequency, summary


def oracle_quantile(values, probability):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return math.nan
    index = (len(ordered) - 1) * probability
    lower = int(index)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (index - lower)


class BCAdversarialTests(unittest.TestCase):
    def test_duplicate_category_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate categories'):
            frequency(['a', 'b'], ['a', 'a', 'b'], 'test', 'group')

    def test_category_unknown_rejected(self):
        with self.assertRaises(ValueError):
            frequency([1, 3], [1, 2], 'test', 'codes')

    def test_missing_does_not_become_zero(self):
        result = frequency([0, float('nan'), 0, 1], [0, 1, 2], 'test', 'score')
        self.assertEqual([r['n'] for r in result], [2, 1, 0])
        self.assertTrue(all(r['n_valid'] == 3 and r['n_missing'] == 1 for r in result))
        self.assertAlmostEqual(result[0]['percent_valid'], 200 / 3)
        self.assertAlmostEqual(result[0]['percent_all'], 50)

    def test_only_missing_values_have_undefined_valid_percent(self):
        result = frequency([float('nan'), float('nan')], [0, 1], 'test', 'score')
        self.assertTrue(all(math.isnan(r['percent_valid']) for r in result))
        self.assertEqual([r['percent_all'] for r in result], [0, 0])

    def test_empty_sample_has_undefined_percent(self):
        result = frequency([], [0, 1], 'test', 'score')
        self.assertTrue(all(math.isnan(r['percent_valid']) and math.isnan(r['percent_all']) for r in result))

    def test_age_half_open_partition_including_topcoded(self):
        out = age_groups([17, 18, 39, 40, 59, 60, 79, 80])
        self.assertTrue(pd.isna(out.iloc[0]))
        self.assertEqual(out.iloc[1:].tolist(), ['18-39', '18-39', '40-59', '40-59', '60-79', '60-79', '80+'])

    def test_integer_phq_support_including_both_endpoints(self):
        self.assertEqual(check_domain([0, 27], 'phq9').tolist(), [0.0, 27.0])
        for value in [-1, 28, .25, float('inf'), -float('inf')]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_domain([value], 'phq9')

    def test_type7_quantiles_even_odd_and_ties(self):
        for values in [[0, 2, 6, 9], [0, 3, 3, 9, 12], [4, 4, 4, 4]]:
            out = summary(values)
            for key, p in [('q1', .25), ('median', .5), ('q3', .75)]:
                self.assertAlmostEqual(out[key], oracle_quantile(values, p))
            self.assertAlmostEqual(out['iqr'], oracle_quantile(values, .75) - oracle_quantile(values, .25))

    def test_sample_standard_deviation_and_singleton(self):
        self.assertAlmostEqual(summary([0, 3, 6])['sample_sd'], 3)
        self.assertTrue(math.isnan(summary([1])['sample_sd']))
        self.assertTrue(math.isnan(summary([])['sample_sd']))

    def test_nonfinite_observed_not_silently_dropped(self):
        for value in [float('inf'), -float('inf')]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                summary([1, value])

    def test_circular_linear_mean_is_not_circular_mean(self):
        value = summary([-11.9, 11.9])['mean']
        self.assertAlmostEqual(value, 0)
        self.assertTrue(-12 <= -11.9 < 12 and -12 <= 11.9 < 12)


class BCIndependentRealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / 'data/processed/local_20261103T142809_850028Z/nhanes_prepared_all.csv.gz'
        cls.raw = pd.read_csv(source)
        run = sorted((ROOT / 'reports/phase1/descriptive').glob('describe_*'))[-1]
        cls.cat = pd.read_csv(run / 'categorical_frequency.csv')
        cls.phq = pd.read_csv(run / 'phq9_distribution.csv')
        cls.numeric = pd.read_csv(run / 'numeric_summary.csv')
        cls.missing = pd.read_csv(run / 'missingness.csv')
        cls.groups = pd.read_csv(run / 'grouped_summary.csv')

    @classmethod
    def sample(cls, sample):
        return cls.raw.loc[cls.raw[sample]]

    def test_all_sex_and_age_counts_percent(self):
        for r in self.cat.itertuples(index=False):
            source = self.sample(r.sample)
            if r.variable == 'RIAGENDR':
                labels = source.RIAGENDR.map({1: 'Male (code 1)', 2: 'Female (code 2)'})
            else:
                def group_age(age):
                    if age < 40:
                        return '18-39'
                    if age < 60:
                        return '40-59'
                    if age < 80:
                        return '60-79'
                    return '80+'
                labels = source.RIDAGEYR.map(group_age)
            count = int((labels == r.category).sum())
            valid = int(labels.notna().sum())
            self.assertEqual((r.n, r.n_total, r.n_valid, r.n_missing), (count, len(source), valid, len(source) - valid))
            self.assertAlmostEqual(r.percent_valid, count * 100 / valid)
            self.assertAlmostEqual(r.percent_all, count * 100 / len(source))
        for _, block in self.cat.groupby(['sample', 'variable']):
            self.assertEqual(block.n.sum(), block.n_valid.iloc[0])

    def test_all_phq_categories_and_empirical_cdf(self):
        for name, group in self.phq.groupby('sample'):
            scores = self.sample(name).phq9.dropna()
            counts = Counter(int(v) for v in scores)
            self.assertEqual(group.category.tolist(), list(range(28)))
            self.assertEqual(group.n.tolist(), [counts.get(k, 0) for k in range(28)])
            self.assertEqual(group.cumulative_n.tolist(), [sum(counts.get(k, 0) for k in range(i + 1)) for i in range(28)])
            self.assertEqual(group.n.sum(), len(scores))
            self.assertAlmostEqual(group.percent_valid.sum(), 100)
            for row in group.itertuples(index=False):
                self.assertAlmostEqual(row.empirical_cdf, row.cumulative_n / len(scores))

    def test_all_29_summary_rows_recomputed(self):
        self.assertEqual(len(self.numeric), 29)
        for row in self.numeric.itertuples(index=False):
            d = self.sample(row.sample)
            values = [float(v) for v in d[row.variable] if not pd.isna(v)]
            self.assertEqual((row.n_total, row.n_valid, row.n_missing), (len(d), len(values), len(d) - len(values)))
            reference = {'mean': statistics.fmean(values), 'median': statistics.median(values),
                         'sample_sd': statistics.stdev(values), 'q1': oracle_quantile(values, .25),
                         'q3': oracle_quantile(values, .75), 'min': min(values), 'max': max(values)}
            reference['iqr'] = reference['q3'] - reference['q1']
            for name, value in reference.items():
                self.assertTrue(math.isclose(getattr(row, name), value, abs_tol=1e-10, rel_tol=1e-10),
                                (row.sample, row.variable, name))
            self.assertEqual(row.quantile_method, 'numpy_linear_type7')

    def test_missingness_table_matches_real_sources(self):
        for row in self.missing.itertuples(index=False):
            source = self.sample(row.sample)[row.variable]
            nvalid = int(source.notna().sum())
            self.assertEqual((row.n_valid, row.n_missing, row.denominator), (nvalid, len(source) - nvalid, len(source)))
            self.assertAlmostEqual(row.percent_missing, 100 * (len(source) - nvalid) / len(source))

    def test_group_count_and_unweighted_moments(self):
        source = self.sample('sample_main')
        for row in self.groups.itertuples(index=False):
            if row.group_variable == 'RIAGENDR':
                sub = source.loc[source.RIAGENDR == (1 if row.group == 'Male (code 1)' else 2)]
            else:
                def label(age):
                    return '18-39' if age < 40 else '40-59' if age < 60 else '60-79' if age < 80 else '80+'
                sub = source.loc[source.RIDAGEYR.map(label) == row.group]
            values = [float(v) for v in sub[row.variable].dropna()]
            self.assertEqual((row.n_persons, row.n_total, row.n_valid), (len(sub), len(sub), len(values)))
            self.assertAlmostEqual(row['mean'] if isinstance(row, dict) else row.mean, statistics.fmean(values))
            self.assertAlmostEqual(row.median, statistics.median(values))

    def test_circular_and_topcode_caveats_are_recorded(self):
        report = sorted((ROOT / 'reports/phase1/descriptive').glob('describe_*'))[-1]
        text = (report / 'interpretation_FA.md').read_text(encoding='utf-8')
        self.assertIn('میانگین و انحراف معیار خطی اختلاف دوری', text)
        self.assertIn('کد گروه ۸۰ سال و بیشتر', text)
        self.assertIn('نه لزوماً کل خواب شبانه‌روز', text)


if __name__ == '__main__':
    unittest.main()
