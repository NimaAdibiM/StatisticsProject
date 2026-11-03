"""B02: compare complete source XPORT column/type inventory with Work's report.

The archived report was produced by Work v00. Its legacy format lacks byte
width/offset; those fields are tested in the new code, not falsely attributed
to the historical run. No codebook semantics (B03) are assessed here.
"""
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from column_inventory import build_column_inventory
from xpt_audit import read_xpt_independent

FILES = ('DEMO_L', 'SLQ_L', 'DPQ_L', 'OCQ_L', 'BMX_L')


def compare_dictionary_to_raw(dictionary, fields_by_file):
    required = {'file', 'variable', 'xpt_kind', 'pandas_dtype'}
    if not required.issubset(dictionary.columns):
        raise AssertionError('B02 report is missing required column-inventory fields')
    if dictionary[['file', 'variable']].duplicated().any():
        raise AssertionError('B02 report contains duplicate file/variable rows')
    if set(dictionary.file) != set(fields_by_file):
        raise AssertionError('B02 report file coverage differs from raw XPT files')
    byte_fields = {'xpt_position', 'xpt_width_bytes', 'xpt_offset_bytes'}
    if byte_fields.intersection(dictionary.columns) and not byte_fields.issubset(dictionary.columns):
        raise AssertionError('B02 report has an incomplete XPORT byte-storage inventory')
    for name, fields in fields_by_file.items():
        rows = dictionary.loc[dictionary.file.eq(name)]
        recorded_names = rows.variable.tolist()
        expected_names = [x['name'] for x in fields]
        if recorded_names != expected_names:
            raise AssertionError(f'B02 {name}: missing/extra/reordered columns')
        for (_, row), field in zip(rows.iterrows(), fields):
            if row['xpt_kind'] != field['kind']:
                raise AssertionError(f"B02 {name}/{field['name']}: wrong storage kind")
            if field['kind'] == 'numeric' and row['pandas_dtype'] not in ('float64', 'int64', 'Float64', 'Int64'):
                raise AssertionError(f"B02 {name}/{field['name']}: nonnumeric stored dtype")
            if field['kind'] == 'character' and row['pandas_dtype'] not in ('object', 'string', 'str'):
                raise AssertionError(f"B02 {name}/{field['name']}: noncharacter stored dtype")
            optional = {'xpt_position': expected_names.index(field['name'])+1,
                        'xpt_width_bytes': field['width'], 'xpt_offset_bytes': field['offset']}
            for key, val in optional.items():
                if key in dictionary.columns and int(row[key]) != val:
                    raise AssertionError(f"B02 {name}/{field['name']}: wrong {key}")


class ColumnInventoryB02(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields_by_file = {}
        for name in FILES:
            p = ROOT / 'data/raw' / (name + '.xpt')
            if not p.is_file():
                raise RuntimeError(f'B02 requires raw data file: {p}')
            _, fields, _ = read_xpt_independent(p, expected_member=name)
            cls.fields_by_file[name] = fields
        pointer = json.loads((ROOT / 'reports/phase1/preparation/latest.json').read_text(encoding='utf-8'))
        cls.report = pd.read_csv(ROOT / pointer['report'] / 'raw_variable_dictionary.csv')

    def test_all_five_files_and_all_73_fields(self):
        self.assertEqual(set(self.fields_by_file), set(FILES))
        self.assertEqual(sum(map(len, self.fields_by_file.values())), 73)
        self.assertEqual(len(self.report), 73)
        compare_dictionary_to_raw(self.report, self.fields_by_file)

    def test_all_raw_storage_kinds_and_record_offsets(self):
        expected = {'DEMO_L': (27, 0), 'SLQ_L': (3, 4), 'DPQ_L': (11, 0),
                    'OCQ_L': (6, 0), 'BMX_L': (22, 0)}
        for name, fields in self.fields_by_file.items():
            with self.subTest(file=name):
                self.assertEqual((sum(f['kind']=='numeric' for f in fields),
                                  sum(f['kind']=='character' for f in fields)), expected[name])
                offset = 0
                for f in fields:
                    self.assertEqual(f['offset'], offset)
                    self.assertEqual(f['width'], 8 if f['kind']=='numeric' else 5)
                    offset += f['width']

    def test_pandas_column_names_and_storage_dtypes_against_xpt(self):
                                                                              
                                                                       
        for name, fields in self.fields_by_file.items():
            with self.subTest(file=name):
                d = pd.read_sas(ROOT/'data/raw'/(name+'.xpt'), format='xport', encoding='cp1252')
                inventory = build_column_inventory(fields, d)
                self.assertEqual([r['variable'] for r in inventory], list(d.columns))
                self.assertEqual(len(inventory), len(fields))

    def test_new_inventory_records_exact_positions_widths_and_offsets(self):
        frame = pd.DataFrame({'SEQN': [1.0, 2.0], 'CLOCK': ['00:00', '23:45']})
        fields = [dict(name='SEQN', kind='numeric', width=8, offset=0),
                  dict(name='CLOCK', kind='character', width=5, offset=8)]
        meta = {'SEQN':'double', 'CLOCK':'string'}
        inv = build_column_inventory(fields, frame, meta)
        self.assertEqual([r['xpt_position'] for r in inv], [1,2])
        self.assertEqual([r['xpt_width_bytes'] for r in inv], [8,5])
        self.assertEqual([r['xpt_offset_bytes'] for r in inv], [0,8])
        self.assertEqual([r['readstat_type'] for r in inv], ['double','string'])

    def test_missing_extra_and_reordered_columns_fail(self):
        frame = pd.DataFrame({'SEQN':[1.0], 'CLOCK':['00:00']})
        fields = [dict(name='SEQN',kind='numeric',width=8,offset=0),
                  dict(name='CLOCK',kind='character',width=5,offset=8)]
        for invalid in [frame.drop(columns='CLOCK'), frame.assign(EXTRA=1.), frame[['CLOCK','SEQN']]]:
            with self.subTest(columns=list(invalid.columns)), self.assertRaisesRegex(ValueError, 'inventory or order'):
                build_column_inventory(fields, invalid)

    def test_incompatible_dataframe_types_are_rejected(self):
        numeric=[dict(name='SCORE',kind='numeric',width=8,offset=0)]
        character=[dict(name='CLOCK',kind='character',width=5,offset=0)]
        for frame,fields in [(pd.DataFrame({'SCORE':['1','2']}),numeric),
                             (pd.DataFrame({'SCORE':[True,False]}),numeric),
                             (pd.DataFrame({'CLOCK':[123,456]}),character),
                             (pd.DataFrame({'CLOCK':['00:00',b'01:00']}),character)]:
            with self.subTest(dtype=str(frame.dtypes.iloc[0])),self.assertRaisesRegex(ValueError, 'incompatible|non-string'):
                build_column_inventory(fields,frame)

    def test_incorrect_readstat_metadata_fails(self):
        fields=[dict(name='X',kind='numeric',width=8,offset=0)]
        frame=pd.DataFrame({'X':[0.]})
        for bad in [{'X':'string'}, {'X':'double', 'Y':'double'}]:
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'ReadStat'):
                build_column_inventory(fields,frame,bad)

    def test_invalid_raw_width_offset_or_duplicate_descriptor_fail(self):
        frame=pd.DataFrame({'X':[1.], 'Y':[2.]})
        for fields in [
            [dict(name='X',kind='numeric',width=8,offset=0),dict(name='Y',kind='numeric',width=8,offset=9)],
            [dict(name='X',kind='numeric',width=4,offset=0),dict(name='Y',kind='numeric',width=8,offset=4)],
            [dict(name='X',kind='numeric',width=8,offset=0),dict(name='X',kind='numeric',width=8,offset=8)]]:
            with self.subTest(fields=fields),self.assertRaises(ValueError):
                build_column_inventory(fields,frame)

    def test_adversarial_missing_extra_duplicate_wrong_kind_and_reordered_report(self):
        report=self.report
        tampered=[
            report.iloc[1:].copy(),
            pd.concat([report, pd.DataFrame([dict(file='DEMO_L',variable='BAD',xpt_kind='numeric',pandas_dtype='float64')])],ignore_index=True),
            pd.concat([report,report.iloc[[0]]],ignore_index=True),
        ]
        wrong=report.copy(); wrong.loc[0,'xpt_kind']='character';tampered.append(wrong)
        wrong_dtype=report.copy(); wrong_dtype.loc[0,'pandas_dtype']='object';tampered.append(wrong_dtype)
        partial_widths=report.copy(); partial_widths['xpt_width_bytes']=8;tampered.append(partial_widths)
        reversed_file=report.copy(); pair=reversed_file.index[reversed_file.file.eq('DEMO_L')][:2].tolist()
        reversed_file.iloc[pair] = reversed_file.iloc[pair[::-1]].to_numpy();tampered.append(reversed_file)
        for row in tampered:
            with self.subTest(rows=len(row)),self.assertRaises(AssertionError):
                compare_dictionary_to_raw(row,self.fields_by_file)


if __name__ == '__main__':
    unittest.main()
