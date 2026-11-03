"""A05 regression tests: no thresholds, exact SAS zeros, special missings.

Uses actual CDC XPT bytes and saved official CDC codebook snapshots. Does not
require pyreadstat, which remains necessary for the end-to-end preparation run.
"""
import math
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from xpt_audit import read_xpt_independent, ibm64
from cdc_codebook import parse_codebook
from numeric_integrity import compare_numeric_column


def direct_raw_counts(path, variable, nrecords):
    """Count literal numeric 8-byte patterns without invoking any float decoder."""
    b = path.read_bytes()
    ncols = int(b[614:618])
    descriptors = []
    for i in range(ncols):
        d = b[640+140*i:640+140*(i+1)]
        descriptors.append((d[8:16].decode('ascii').strip(),
                            int.from_bytes(d[4:6],'big'),
                            int.from_bytes(d[84:88],'big')))
    width = sum(x[1] for x in descriptors)
    name, size, pos = next(x for x in descriptors if x[0] == variable)
    assert size == 8
    start = 640 + ((ncols*140+79)//80)*80 + 80
    zero = missing = 0
    missing_tags = {}
    for j in range(nrecords):
        token = b[start+j*width+pos:start+j*width+pos+8]
        zero += (token == b'\0'*8)
        if token[:1] in [b'.',b'_'] + [bytes([i]) for i in range(65,91)] and token[1:] == b'\0'*7:
            missing += 1
            missing_tags[token[0:1].decode()] = missing_tags.get(token[0:1].decode(),0)+1
    return zero, missing, missing_tags


class IndependentNumericTests(unittest.TestCase):
    def test_01_true_zero_and_sign_are_not_assumed_missing(self):
        self.assertEqual(ibm64(bytes.fromhex('0000000000000000')), (0.0, None))
        for raw,val in [('4110000000000000',1.),('c110000000000000',-1.),
                        ('4080000000000000',.5),('4120000000000000',2.)]:
            with self.subTest(raw=raw):
                self.assertEqual(ibm64(bytes.fromhex(raw)),(val,None))

    def test_02_legitimate_tiny_positive_not_replaced_with_zero(self):
                                                                          
                                                                           
        tiny, tag = ibm64(bytes.fromhex('0010000000000000'))
        self.assertIsNone(tag)
        self.assertEqual(tiny, 5.397605346934028e-79)
        self.assertNotEqual(tiny, 0.)
        self.assertEqual(ibm64(bytes(8)),(0.,None))

    def test_03_sas_missing_tags_are_not_zero(self):
        for marker in '._ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            with self.subTest(marker=marker):
                value,tag = ibm64(marker.encode('ascii') + bytes(7))
                self.assertTrue(math.isnan(value))
                self.assertEqual(tag,marker)

    def test_04_audit_accepts_valid_primary_with_zeros_and_sas_missing(self):
        ref=[0.,2.,float('nan'),5.397605346934028e-79]
        result=compare_numeric_column(pd.Series(ref),ref,{'.':1})
        self.assertEqual(result,dict(mismatches=0,primary_zero=1,raw_zero=1,
                                     primary_missing=1,raw_missing=1,tagged_missing=1))

    def test_05_audit_rejects_pandas_style_false_positive_for_zero(self):
        tiny=5.397605346934028e-79
        result=compare_numeric_column(pd.Series([tiny,2.]),[0.,2.],{})
        self.assertEqual(result['mismatches'],1)
        self.assertEqual((result['primary_zero'],result['raw_zero']),(0,1))

    def test_06_audit_rejects_missing_falsely_replaced_with_zero(self):
        result=compare_numeric_column(pd.Series([0.,0.]),[0.,float('nan')],{'.':1})
        self.assertEqual(result['mismatches'],1)
        self.assertEqual((result['primary_missing'],result['tagged_missing']),(0,1))

    def test_07_audit_requires_matching_row_count_and_numeric_type(self):
        with self.assertRaises(ValueError):
            compare_numeric_column(pd.Series([0.]),[0.,1.],{})
        with self.assertRaises(TypeError):
            compare_numeric_column(pd.Series(['0']),[0.],{})

    def test_08_real_raw_bytes_versus_independent_values_in_all_five_files(self):
        expected={
            'DEMO_L': [('WTMEC2YR',3073,0),('INDFMPIR',100,2041)],
            'DPQ_L': [('DPQ010',3703,818),('DPQ030',2772,821)],
            'SLQ_L': [('SLD012',0,113),('SLD013',0,114)],
            'OCQ_L': [('OCD150',0,None)],
            'BMX_L': [('BMXBMI',0,389)],
        }
        for file, checks in expected.items():
            p=ROOT/'data/raw'/f'{file}.xpt'
            values,fields,tags=read_xpt_independent(p,expected_member=file)
            for col,expected_zero,expected_missing in checks:
                with self.subTest(file=file,col=col):
                    zeros,missing,tag_counts=direct_raw_counts(p,col,len(values['SEQN']))
                    self.assertEqual(zeros,expected_zero)
                    self.assertEqual(sum(v==0 for v in values[col]),zeros)
                    self.assertEqual(sum(math.isnan(v) for v in values[col]),missing)
                    self.assertEqual(tags[col],tag_counts)
                    if expected_missing is not None:
                        self.assertEqual(missing,expected_missing)

    def test_09_official_cdc_counts_confirm_key_zeros_and_missing(self):
        d=parse_codebook(ROOT/'docs/cdc/DEMO_L.htm')
        p=parse_codebook(ROOT/'docs/cdc/DPQ_L.htm')
        b=parse_codebook(ROOT/'docs/cdc/BMX_L.htm')
        official=lambda book,col,code: next(x['count'] for x in book[col]['frequencies'] if x['code']==code)
        self.assertEqual(official(d,'WTMEC2YR','0'),3073)
        self.assertEqual(official(p,'DPQ010','0'),3703)
        self.assertEqual(official(p,'DPQ030','0'),2772)
        self.assertEqual(official(p,'DPQ010','.'),818)
        self.assertEqual(official(b,'BMXBMI','.'),389)

    def test_10_no_numeric_tiny_value_substitution_in_primary_source_code(self):
        src=(ROOT/'src/phase1_prepare.py').read_text(encoding='utf-8')
        self.assertIn('pyreadstat.read_xport',src)
        self.assertIn('compare_numeric_column(a,independent[c],tags[c])',src)
        self.assertIn("'_IBM_decode'",src)
                                                                             
                                                          


if __name__=='__main__': unittest.main()
