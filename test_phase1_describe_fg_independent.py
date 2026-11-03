from pathlib import Path
import hashlib
import math
import os
import re
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from phase1_describe import FIGURE_NAMES, make_figures
from phase1_describe_report import write_reports


class FigureAndInterpretationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        run_id = os.environ.get('NHANES_PART2_TEST_RUN_ID')
        if run_id:
            cls.report = ROOT / 'reports/phase1/descriptive' / run_id
            cls.figures = ROOT / 'figures/phase1/descriptive' / run_id
        else:
            latest = json.loads((ROOT / 'reports/phase1/descriptive/latest.json').read_text(encoding='utf-8'))
            cls.report = ROOT / latest['report']
            cls.figures = ROOT / latest['figures']
        prep = json.loads((ROOT / 'reports/phase1/preparation/latest.json').read_text(encoding='utf-8'))
        cls.all = pd.read_csv(ROOT / prep['processed'].replace('\\', '/') / 'nhanes_prepared_all.csv.gz', keep_default_na=False, na_values=['NA'], float_precision='round_trip')
        cls.main = cls.all[cls.all.sample_main].copy()
        cls.tables = {name: pd.read_csv(cls.report / name, keep_default_na=False, na_values=['NA']) for name in (
            'sample_counts.csv', 'numeric_summary.csv', 'phq9_distribution.csv', 'histogram_bins.csv',
            'weighted_comparison.csv', 'grouped_summary.csv', 'missingness.csv')}

    def test_f01_all_five_real_images_are_distinct_and_legible_size(self):
        digests = set()
        for name in FIGURE_NAMES:
            p = self.figures / name
            with Image.open(p) as img:
                img.verify()
            with Image.open(p) as img:
                self.assertGreaterEqual(img.width, 1700)
                self.assertGreaterEqual(img.height, 1100)
                small = np.array(img.convert('L').resize((128, 82)))
                self.assertGreater(float(np.std(small)), 10.0)
            digests.add(hashlib.sha256(p.read_bytes()).hexdigest())
        self.assertEqual(len(digests), 5)

    def test_f02_phq9_zero_and_all_scores_recounted_independently(self):
        d = self.tables['phq9_distribution.csv'].query("sample == 'sample_main'").sort_values('category')
        self.assertEqual(d.category.to_list(), list(range(28)))
        values = self.main.phq9.to_numpy(dtype=float)
        for score, count in zip(d.category, d.n):
            self.assertEqual(int(count), int(np.count_nonzero(values == score)))
        self.assertEqual(int(d.n.sum()), 5340)
        self.assertEqual(int(d.iloc[0].n), 1315)

    def test_f03_duration_bins_recounted_without_plotting_code(self):
        d = self.tables['histogram_bins.csv']
        d = d[d.variable == 'duration_diff_clock_h'].reset_index(drop=True)
        values = self.main.duration_diff_clock_h.to_numpy(dtype=float)
        self.assertEqual(d.bin_left.tolist(), list(np.arange(-24, 24, .5)))
        counts = np.zeros(len(d), dtype=np.int64)
        for v in values:
            idx = math.floor((v + 24) / .5)
            if idx == len(counts):
                idx -= 1
            counts[idx] += 1
        self.assertTrue(np.array_equal(counts, d.n.to_numpy(dtype=np.int64)))
        self.assertEqual(int(counts.sum()), len(values))
        self.assertTrue(np.any(values < 0) and np.any(values > 0))

    def test_f04_midpoint_bins_recounted_and_ties(self):
        d = self.tables['histogram_bins.csv']
        d = d[d.variable == 'midpoint_diff_signed_h'].reset_index(drop=True)
        values = self.main.midpoint_diff_signed_h.to_numpy(dtype=float)
        self.assertTrue(np.all(values >= -12) and np.all(values < 12))
        self.assertEqual(int(np.sum(values == -12)), 2)
        counts = np.zeros(len(d), dtype=np.int64)
        for v in values:
            counts[math.floor((v + 12) / .5)] += 1
        self.assertTrue(np.array_equal(counts, d.n.to_numpy(dtype=np.int64)))
        self.assertEqual(int(counts.sum()), 5340)

    def test_f05_boxplot_groups_match_csv_without_program_group_helpers(self):
        rows = self.tables['grouped_summary.csv']
        rows = rows[(rows.variable == 'phq9') & (rows.group_variable == 'age_group')]
        self.assertEqual(len(rows), 4)
        for group, low, high in [('18-39', 18, 40), ('40-59', 40, 60), ('60-79', 60, 80), ('80+', 80, 81)]:
            d = self.main.loc[self.main.RIDAGEYR.between(low, high, inclusive='left'), 'phq9'].to_numpy()
            row = rows[rows.group == group].iloc[0]
            self.assertEqual(len(d), int(row.n_persons))
            self.assertTrue(math.isclose(float(np.median(d)), row['median'], abs_tol=1e-12))
            self.assertTrue(np.allclose(np.quantile(d, [.25, .75]), [row.q1, row.q3], atol=1e-12))

    def test_f06_sex_weighted_bars_match_real_people(self):
        rows = self.tables['weighted_comparison.csv']
        rows = rows[rows.estimand == 'proportion']
        self.assertEqual(len(rows), 2)
        w = self.main.WTMEC2YR.to_numpy(dtype=float)
        self.assertTrue(np.isfinite(w).all() and (w > 0).all())
        for row in rows.itertuples():
            code = 1 if 'code 1' in row.category else 2
            x = (self.main.RIAGENDR.to_numpy() == code).astype(float)
            self.assertTrue(math.isclose(float(x.mean()), row.unweighted, abs_tol=1e-13))
            self.assertTrue(math.isclose(float(np.dot(w, x) / np.sum(w)), row.weighted, abs_tol=1e-13))
            self.assertEqual(int(row.n), len(self.main))

    def test_f07_annotations_are_not_hardcoded_to_current_sample(self):
        source = (ROOT / 'src/phase1_describe.py').read_text(encoding='utf-8')
        self.assertNotIn('valid score denominator = 5,340', source)
        self.assertNotIn('both summaries; n = 5,340', source)
        self.assertIn('int(phq.n.sum())', source)
        self.assertIn('int(pairs.n.iloc[0])', source)
        with Image.open(self.figures / FIGURE_NAMES[4]) as img:
            self.assertGreater(img.width, img.height)

    def test_g01_eight_real_findings_and_zero_percent_match(self):
        text = (self.report / 'interpretation_FA.md').read_text(encoding='utf-8')
        for i in '۱۲۳۴۵۶۷۸':
            self.assertRegex(text, re.escape(i) + r'\. ')
        self.assertIn('1,315', text)
        self.assertIn('24.625', text)
        self.assertIn('0.563', text)
        self.assertIn('3.982', text)
        self.assertIn('5,340', text)

    def test_g01_narrative_score27_comes_from_current_table(self):
        text = (ROOT / 'src/phase1_describe_report.py').read_text(encoding='utf-8')
        self.assertIn('int(phq.loc[27, "n"])', text)
        self.assertNotIn('نمره ۲۷ با فراوانی صفر', text)
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp)
            tables = {name: df.copy() for name, df in self.tables.items()}
            phq = tables['phq9_distribution.csv']
            mask = phq['sample'].eq('sample_main') & phq.category.eq(27)
            self.assertEqual(int(mask.sum()), 1)
            phq.loc[mask, 'n'] = 9
            samples = {'all_prepared': self.all, 'adult18': self.all.loc[self.all.adult18],
                       'sample_main': self.main, 'sample_auxiliary_bmi_adult': self.all.loc[self.all.sample_auxiliary_bmi_adult],
                       'sample_sensitivity_nonantipodal': self.all.loc[self.all.sample_sensitivity_nonantipodal],
                       'sample_sensitivity_no_clock_extremes': self.all.loc[self.all.sample_sensitivity_no_clock_extremes]}
            write_reports(ROOT, sub, self.figures, samples, tables)
            changed = (sub / 'interpretation_FA.md').read_text(encoding='utf-8')
            self.assertIn('نمره ۲۷ با فراوانی 9', changed)

    def test_g02_outputs_have_explanations_not_just_filename_list(self):
        text = (self.report / 'interpretation_FA.md').read_text(encoding='utf-8')
        for file in ('numeric_summary.csv', 'phq9_distribution.csv', 'grouped_summary.csv',
                     'weighted_comparison.csv', 'missingness.csv', '01_phq9_distribution.png', '05_weighted_sex.png'):
            self.assertIn(file, text)
        self.assertIn('چولگی', text)
        self.assertIn('مخرج', text)

    def test_g03_g04_scientific_limitations_and_noninferential(self):
        text = (self.report / 'interpretation_FA.md').read_text(encoding='utf-8')
        for term in ('خودگزارشی', 'کامل‌مورد', 'عدم پاسخ', '۸۰', 'دوری', 'سوگیری',
                     'فاصله اطمینان', 'آزمون فرض', 'علت', 'تشخیصی'):
            self.assertIn(term, text)
        self.assertIn('در این اجرا خطای معیار، فاصله اطمینان، آزمون فرض، رگرسیون یا ادعای تشخیصی ساخته نشده است', text)

    def test_g05_question_feasibility_and_card_preserved(self):
        text = (self.report / 'interpretation_FA.md').read_text(encoding='utf-8')
        self.assertIn('پیشنهاد برای نهایی‌سازی', text)
        self.assertIn('دو اختلاف خواب', text)
        self.assertIn('برتری هیچ شاخصی را اثبات نمی‌کنند', text)
        self.assertTrue((ROOT / 'PROJECT_CARD.md').is_file())

    def test_g06_every_14_requirements_mapped_and_completion_is_honest(self):
        d = pd.read_csv(self.report / 'requirements_coverage.csv')
        digits = '۰۱۲۳۴۵۶۷۸۹'
        common = {'مشترک' + digits[i] for i in range(1,10)} | {'مشترک۱۰-پیشنهاد', 'مشترک۱۰-نهایی'}
        special = {'الف' + digits[i] for i in range(1,5)}
        self.assertTrue((common | special).issubset(set(d.requirement)))
        for requirement in ['مشترک۶','مشترک۷','مشترک۸','مشترک۹','الف۳']:
            self.assertEqual(d.loc[d.requirement == requirement, 'status_FA'].iloc[0], 'این قسمت تولید شده')
        for requirement in ['مشترک۱۰-نهایی','خروجی-PDF','خروجی-GitHub']:
            self.assertIn('باقی', d.loc[d.requirement == requirement, 'status_FA'].iloc[0])
        self.assertFalse((ROOT / 'reports/phase1.pdf').exists())
        for name in FIGURE_NAMES:
            self.assertTrue((self.figures / name).is_file())

    def test_f06_bad_inconsistent_weighted_denominators_rejected(self):
        d = pd.DataFrame({'RIAGENDR': [1, 2], 'phq9': [0, 1], 'RIDAGEYR': [20, 50],
                          'duration_diff_clock_h': [1., 0.], 'midpoint_diff_signed_h': [-1., 0.],
                          'WTMEC2YR': [1., 2.]})
        tables = {'phq9_distribution.csv': pd.DataFrame({'sample': ['sample_main']*28,'category':range(28),'n':[1,1]+[0]*26}),
                  'weighted_comparison.csv': pd.DataFrame({'estimand':['proportion','proportion'],
                      'category':['Male (code 1)','Female (code 2)'], 'unweighted':[.5,.5],
                      'weighted':[1/3,2/3], 'n':[2,3]})}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'Inconsistent denominator'):
                make_figures({'sample_main':d},tables,Path(tmp))

if __name__ == '__main__':
    unittest.main()
