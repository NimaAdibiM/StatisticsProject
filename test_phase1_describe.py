from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import tokenize
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from phase1_describe import (AGE_GROUPS, age_groups, allocate_run, bool_column, build_tables, check_domain,
                             frequency, load_prepared, numeric, project_path, select_samples, sex_groups,
                             sha256, summary, verify_part1, weighted_pair)
from phase1_part2_verify import reference_quantile, png_details, verify_fingerprints


class WeightedTests(unittest.TestCase):
    def test_hand_calculated_mean(self):
        result = weighted_pair([1, 3, 8], [1, 2, 1], [11, 12, 13])
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['sum_weights'], 4)
        self.assertEqual(result['unweighted'], 4)
        self.assertEqual(result['weighted'], 3.75)
        self.assertEqual(result['weighted_minus_unweighted'], -.25)

    def test_hand_calculated_proportion(self):
        result = weighted_pair([0, 1, 1], [2, 1, 3])
        self.assertAlmostEqual(result['unweighted'], 2 / 3)
        self.assertAlmostEqual(result['weighted'], 4 / 6)

    def test_equal_weights(self):
        result = weighted_pair([0, 2, 9], [7, 7, 7])
        self.assertEqual(result['weighted'], result['unweighted'])

    def test_invalid_weights_and_missing_values_shared_mask(self):
        result = weighted_pair([1, 100, 100, 100, 100, 100, np.nan, 3], [1, 0, -1, np.inf, -np.inf, np.nan, 2, 2])
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['n_excluded'], 6)
        self.assertEqual(result['n_invalid_or_missing_value'], 1)
        self.assertEqual(result['n_invalid_weight_with_valid_value'], 5)
        self.assertEqual(result['unweighted'], 2)
        self.assertAlmostEqual(result['weighted'], 7 / 3)

    def test_infinite_value_excluded_not_zero(self):
        result = weighted_pair([0, np.inf, 2], [1, 100, 1])
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['unweighted'], 1)

    def test_zero_denominator(self):
        result = weighted_pair([1, 2], [0, -1])
        self.assertEqual(result['sum_weights'], 0)
        self.assertEqual(result['n'], 0)
        self.assertTrue(math.isnan(result['unweighted']))
        self.assertTrue(math.isnan(result['weighted']))

    def test_empty_pair(self):
        self.assertEqual(weighted_pair([], [])['n'], 0)

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            weighted_pair([1], [1, 2])
        with self.assertRaises(ValueError):
            weighted_pair([1], [1], [1, 2])

    def test_weight_overflow_rejected(self):
        with np.errstate(over='ignore'), self.assertRaises(ValueError):
            weighted_pair([1, 1], [1e308, 1e308])

    def test_scale_invariance(self):
        a = weighted_pair([1, 5, 2], [2, 1, 3])
        b = weighted_pair([1, 5, 2], [20, 10, 30])
        self.assertEqual(a['weighted'], b['weighted'])
        self.assertEqual(a['n'], b['n'])

    def test_shared_ids_hash(self):
        a = weighted_pair([1, 2, np.nan], [1, 1, 1], [9, 3, 7])
        self.assertEqual(a['same_people_sha256'], hashlib.sha256(b'3\n9').hexdigest())


class DomainTests(unittest.TestCase):
    def test_age_partition_boundaries(self):
        result = age_groups([17, 18, 39, 40, 59, 60, 79, 80, np.nan])
        self.assertTrue(pd.isna(result.iloc[0]))
        self.assertEqual(result.iloc[1:8].tolist(), ['18-39', '18-39', '40-59', '40-59', '60-79', '60-79', '80+'])
        self.assertTrue(pd.isna(result.iloc[-1]))
        self.assertEqual(tuple(result.cat.categories), AGE_GROUPS)

    def test_impossible_or_noninteger_age_rejected(self):
        for value in (-1, 81, 18.5, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                age_groups([value])

    def test_released_80_not_replaced_with_85(self):
        self.assertEqual(summary([79, 80])['mean'], 79.5)
        self.assertEqual(age_groups([80]).iloc[0], '80+')

    def test_sex_codes_nominal(self):
        self.assertEqual(sex_groups([1, 2]).tolist(), ['Male (code 1)', 'Female (code 2)'])
        self.assertTrue(pd.isna(sex_groups([np.nan]).iloc[0]))
        for value in (0, 3, 7, 9):
            with self.subTest(value=value), self.assertRaises(ValueError):
                sex_groups([value])

    def test_phq_zero_and_missing_distinct(self):
        x = check_domain([0, np.nan, 27], 'phq9')
        self.assertEqual(x.iloc[0], 0)
        self.assertTrue(pd.isna(x.iloc[1]))
        self.assertEqual(summary(x)['n_valid'], 2)

    def test_invalid_phq_not_zero(self):
        for value in (-1, 28, 1.5, np.inf, 'invalid'):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                check_domain([value], 'phq9')

    def test_midpoint_half_open_range(self):
        check_domain([-12, -11.999, 0, 11.999, np.nan], 'midpoint_diff_signed_h')
        for value in (-12.001, 12, 12.001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_domain([value], 'midpoint_diff_signed_h')
        check_domain([0, 12], 'midpoint_diff_abs_h')

    def test_empty_summary_and_single_sd(self):
        result = summary([])
        self.assertEqual(result['n_valid'], 0)
        self.assertTrue(math.isnan(result['mean']))
        self.assertTrue(math.isnan(summary([4])['sample_sd']))

    def test_quantiles_sd_hand_example(self):
        result = summary([0, 1, 2, 7, np.nan])
        self.assertEqual(result['q1'], .75)
        self.assertEqual(result['median'], 1.5)
        self.assertEqual(result['q3'], 3.25)
        self.assertEqual(result['iqr'], 2.5)
        self.assertAlmostEqual(result['sample_sd'], math.sqrt(29 / 3))
        self.assertEqual(reference_quantile([0, 1, 2, 7], .75), result['q3'])

    def test_summary_infinity_rejected(self):
        with self.assertRaises(ValueError):
            summary([0, np.inf])

    def test_frequency_support_and_missing(self):
        rows = frequency([0, 0, 2, np.nan], [0, 1, 2], 'test', 'value')
        self.assertEqual([r['n'] for r in rows], [2, 0, 1])
        self.assertEqual(rows[0]['n_missing'], 1)
        self.assertAlmostEqual(rows[0]['percent_valid'], 200 / 3)
        self.assertEqual(rows[0]['percent_all'], 50)

    def test_empty_groups_preserved_and_zero_denominator_missing(self):
        rows = frequency([], AGE_GROUPS, 'test', 'age_group')
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(math.isnan(r['percent_valid']) for r in rows))
        self.assertTrue(all(r['n'] == 0 for r in rows))

    def test_unknown_category_rejected(self):
        with self.assertRaises(ValueError):
            frequency([3], [1, 2], 'test', 'sex')

    def test_boolean_false_not_truthy_string(self):
        frame = pd.DataFrame({'flag': ['True', 'False']})
        self.assertEqual(bool_column(frame, 'flag').tolist(), [True, False])
        for value in ('TRUE', '', np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bool_column(pd.DataFrame({'flag': [value]}), 'flag')


class FileSafetyTests(unittest.TestCase):
    def test_windows_and_posix_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(project_path(tmp, 'data\\processed\\run'), Path(tmp) / 'data/processed/run')
            self.assertEqual(project_path(tmp, 'data/processed/run'), Path(tmp) / 'data/processed/run')

    def test_unsafe_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in ('../data', 'data/../other', '/tmp/x', 'C:\\x', 'C:x', '\\\\server\\x', 'data//x', '.', 'data/./x'):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    project_path(tmp, path)

    def test_run_overwrite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocate_run(tmp, 'describe_test')
            with self.assertRaises(FileExistsError):
                allocate_run(tmp, 'describe_test')

    def test_run_id_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            allocate_run(tmp, 'describe_../x')

    def test_unique_run_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertNotEqual(allocate_run(tmp)[0], allocate_run(tmp)[0])

    def test_changed_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input'
            path.write_bytes(b'old')
            provenance = {'input_hashes': {'input': sha256(path)}, 'code_hashes': {'input': sha256(path)}}
            verify_fingerprints(Path(tmp), provenance)
            path.write_bytes(b'new')
            with self.assertRaises(AssertionError):
                verify_fingerprints(Path(tmp), provenance)

    def test_invalid_png_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.png'
            path.write_bytes(b'not an image')
            with self.assertRaises(Exception):
                png_details(path)

    def test_new_python_files_have_no_comments_or_docstrings(self):
        names = ('src/phase1_describe.py', 'src/phase1_describe_report.py', 'scripts/phase1_part2_delivery.py',
                 'scripts/phase1_part2_verify.py', 'tests/test_phase1_describe.py', 'tests/test_phase1_describe_delivery.py')
        for name in names:
            path = ROOT / name
            with path.open('rb') as stream:
                self.assertFalse(any(t.type == tokenize.COMMENT for t in tokenize.tokenize(stream.readline)), name)
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.assertIsNone(ast.get_docstring(node), name)


class RealPreparedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.samples, _, cls.pointer = load_prepared(ROOT)

    def test_reference_counts(self):
        self.assertEqual(len(self.data), 11933)
        self.assertEqual(len(self.samples['adult18']), 8153)
        self.assertEqual(len(self.samples['sample_main']), 5340)
        self.assertEqual(len(self.samples['sample_auxiliary_bmi_adult']), 6235)

    def test_accepted_files_untouched(self):
        self.assertEqual(verify_part1(ROOT)['status'], 'PASS')

    def test_main_no_implicit_extra_drop(self):
        self.assertEqual(set(self.samples['sample_main'].SEQN), set(self.data.loc[self.data.sample_main, 'SEQN']))
        tables = build_tables(self.samples)
        rows = tables['weighted_comparison.csv']
        self.assertTrue(rows[rows['sample'].eq('sample_main')].n.eq(5340).all())

    def test_bmi_independent_of_main(self):
        bmi = self.samples['sample_auxiliary_bmi_adult']
        self.assertTrue((~bmi.sample_main).any())
        tables = build_tables(self.samples)
        row = tables['numeric_summary.csv'].query("variable == 'BMXBMI'").iloc[0]
        self.assertEqual(row.n_valid, 6235)
        self.assertAlmostEqual(row['mean'], bmi.BMXBMI.mean())

    def test_antipodal_and_extreme_flags_retained(self):
        main = self.samples['sample_main']
        self.assertGreater(int(main.midpoint_antipodal.sum()), 0)
        self.assertEqual(len(self.samples['sample_sensitivity_nonantipodal']), len(main) - int(main.midpoint_antipodal.sum()))
        self.assertTrue(main.free_duration_clock_extreme.any() or main.work_duration_clock_extreme.any())

    def test_all_ages_exactly_one_group(self):
        main = self.samples['sample_main']
        groups = age_groups(main.RIDAGEYR)
        self.assertFalse(groups.isna().any())
        self.assertEqual(sum(int(groups.eq(g).sum()) for g in AGE_GROUPS), len(main))

    def test_phq_distribution_retains_zero_and_empty_27(self):
        rows = frequency(self.samples['sample_main'].phq9, range(28), 'sample_main', 'phq9')
        self.assertEqual(len(rows), 28)
        self.assertGreater(rows[0]['n'], 0)
        self.assertEqual(rows[27]['n'], 0)
        self.assertEqual(sum(r['n'] for r in rows), 5340)


if __name__ == '__main__':
    unittest.main()
