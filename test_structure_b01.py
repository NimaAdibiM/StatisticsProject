"""B01: independently audit source-level rows, columns and SEQN uniqueness.

All real-data assertions use raw XPORT bytes decoded independently from the
production pyreadstat reader; the program's structure.csv is then checked
against those independently computed facts. No fixed target counts are used
as substitutes for counting the raw records.
"""
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from xpt_audit import read_xpt_independent

FILES = ('DEMO_L', 'SLQ_L', 'DPQ_L', 'OCQ_L', 'BMX_L')
                                                                                     
KNOWN_SHAPES = {
    'DEMO_L': (11933, 27), 'SLQ_L': (8501, 7), 'DPQ_L': (6337, 11),
    'OCQ_L': (8501, 6), 'BMX_L': (8860, 22),
}


def independent_structure(root=ROOT):
    records = {}
    for name in FILES:
        path = root / 'data/raw' / (name + '.xpt')
        if not path.is_file():
            raise FileNotFoundError(f'B01 requires source XPT, missing: {path}')
        values, fields, _ = read_xpt_independent(path, expected_member=name)
        keys = pd.Series(values['SEQN'])
        table = pd.DataFrame(values)
        row_count = len(keys)
        nonmissing = keys.dropna()
        records[name] = dict(
            file=name, rows=row_count, columns=len(fields),
            unique_seqn=int(nonmissing.nunique()),
            missing_seqn=int(keys.isna().sum()),
            duplicate_id_excess=int(nonmissing.duplicated().sum()),
            duplicate_id_rows=int(nonmissing.duplicated(keep=False).sum()),
            identical_row_excess=int(table.duplicated().sum()),
            identical_rows_all=int(table.duplicated(keep=False).sum()),
            duplicate_payload_excess_excluding_identifier=int(
                table.drop(columns='SEQN').duplicated().sum()),
            seqn_all_finite_positive_integer=bool(
                np.isfinite(nonmissing.astype(float)).all()
                and nonmissing.gt(0).all()
                and nonmissing.mod(1).eq(0).all()),
            variable_names=tuple(f['name'] for f in fields),
        )
    return records



def compare_report_to_raw(report, raw):
    """Raise on missing/extra files or any disagreement in the B01 metrics."""
    if not report.index.is_unique or set(report.index) != set(raw):
        raise AssertionError('B01 report file set/uniqueness does not match raw files')
    for name, observed in raw.items():
        for key in ('rows', 'columns', 'unique_seqn', 'duplicate_id_excess',
                    'duplicate_id_rows', 'identical_row_excess',
                    'identical_rows_all', 'duplicate_payload_excess_excluding_identifier'):
            actual = int(report.at[name, key])
            if actual != observed[key]:
                raise AssertionError(f'B01 mismatch {name}/{key}: {actual} != {observed[key]}')


class StructureB01(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = independent_structure()
        pointer = ROOT / 'reports/phase1/preparation/latest.json'
        if not pointer.is_file():
            raise AssertionError('B01 needs a real preparation report: latest.json is absent')
        spec = json.loads(pointer.read_text(encoding='utf-8'))
        report = ROOT / spec['report'] / 'structure.csv'
        if not report.is_file():
            raise AssertionError(f'B01 needs a real structure.csv; missing: {report}')
        cls.report = pd.read_csv(report).set_index('file')

    def test_source_file_set(self):
        self.assertEqual(set(self.raw), set(FILES))
        self.assertEqual(set(self.report.index), set(FILES))
        self.assertTrue(self.report.index.is_unique)

    def test_independently_decoded_shapes_match_release(self):
        for name, expected in KNOWN_SHAPES.items():
            with self.subTest(name=name):
                self.assertEqual((self.raw[name]['rows'], self.raw[name]['columns']), expected)

    def test_identifiers_valid_and_unique_in_every_source(self):
        for name, row in self.raw.items():
            with self.subTest(name=name):
                self.assertEqual(row['missing_seqn'], 0)
                self.assertTrue(row['seqn_all_finite_positive_integer'])
                self.assertEqual(row['unique_seqn'], row['rows'])
                self.assertEqual(row['duplicate_id_excess'], 0)
                self.assertEqual(row['duplicate_id_rows'], 0)

    def test_report_counts_agree_with_independent_data(self):
        compare_report_to_raw(self.report, self.raw)

    def test_source_count_reconciliation(self):
        for name, observed in self.raw.items():
            with self.subTest(name=name):
                self.assertEqual(observed['rows'], (observed['unique_seqn']
                    + observed['duplicate_id_excess'] + observed['missing_seqn']))
                self.assertLessEqual(observed['identical_row_excess'], observed['duplicate_id_excess'])
                self.assertLessEqual(observed['duplicate_id_excess'], observed['duplicate_id_rows'])
                self.assertLessEqual(observed['identical_row_excess'], observed['identical_rows_all'])

    def test_duplicate_payload_is_not_duplicate_person(self):
                                                                                   
        d = pd.DataFrame({'SEQN': [11, 12, 13], 'DPQ010': [0, 0, 1]})
        self.assertEqual(int(d.SEQN.duplicated().sum()), 0)
        self.assertEqual(int(d.duplicated().sum()), 0)
        self.assertEqual(int(d.drop(columns='SEQN').duplicated().sum()), 1)
                                                                                    
                                                          
        wrong = pd.DataFrame({'SEQN': [11, 11], 'DPQ010': [0, 1]})
        self.assertEqual(int(wrong.SEQN.duplicated().sum()), 1)
        self.assertEqual(int(wrong.duplicated().sum()), 0)

    def test_changed_report_count_is_detected(self):
                                                                              
        corrupted = self.report.copy()
        corrupted.at['DEMO_L', 'rows'] = int(corrupted.at['DEMO_L', 'rows']) + 1
        with self.assertRaisesRegex(AssertionError, 'DEMO_L/rows'):
            compare_report_to_raw(corrupted, self.raw)


if __name__ == '__main__':
    unittest.main()
