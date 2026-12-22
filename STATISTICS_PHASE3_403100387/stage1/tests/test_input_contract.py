import gzip
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from validate_input import ROOT,load_contract,load_data,run,validate_frame


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.input_path=Path(os.environ['PHASE3_TEST_INPUT'])
        cls.contract,cls.refs=load_contract()
        cls.df,cls.hashes=load_data(cls.input_path,cls.contract)

    def test_reference_pass(self):
        result=validate_frame(self.df,self.contract,self.refs)
        self.assertEqual(result['status'],'PASS')
        self.assertEqual(result['counts']['main'],5340)
        self.assertFalse(result['inference_executed'])

    def test_payload_same_gzip_metadata_changed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'same.csv.gz'
            p.write_bytes(gzip.compress(gzip.decompress(self.input_path.read_bytes()),mtime=12345678))
            frame,hashes=load_data(p,self.contract)
            self.assertTrue(hashes['csv_payload_match'])
            self.assertFalse(hashes['gzip_bytes_match'])
            self.assertEqual(len(frame),len(self.df))

    def test_changed_payload_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'changed.csv.gz'; p.write_bytes(gzip.compress(gzip.decompress(self.input_path.read_bytes())+b'\n'))
            result=run(p,Path(d)/'status.json')
            self.assertEqual(result['status'],'FAIL')
            self.assertIn('SHA-256',result['error'])

    def test_truncated_input_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'truncated.gz'; p.write_bytes(self.input_path.read_bytes()[:100])
            self.assertEqual(run(p,Path(d)/'status.json')['status'],'FAIL')

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError,'Schema'):
            validate_frame(self.df.drop(columns=['SLQ300']),self.contract,self.refs)

    def test_duplicate_identity(self):
        frame=self.df.copy(); frame.loc[1,'SEQN']=frame.loc[0,'SEQN']
        with self.assertRaisesRegex(ValueError,'duplicate SEQN'):
            validate_frame(frame,self.contract,self.refs)

    def test_changed_cohort_flag(self):
        frame=self.df.copy(); ix=frame.index[frame.sample_main][0]; frame.loc[ix,'sample_main']=False
        with self.assertRaisesRegex(ValueError,'Flag mismatch: sample_main'):
            validate_frame(frame,self.contract,self.refs)

    def test_changed_phq(self):
        frame=self.df.copy(); ix=frame.index[frame.sample_main][0]; frame.loc[ix,'phq9']+=1
        with self.assertRaisesRegex(ValueError,'Numeric mismatch: phq9'):
            validate_frame(frame,self.contract,self.refs)

    def test_invalid_weight(self):
        frame=self.df.copy(); frame.loc[0,'WTMEC2YR']=-1
        with self.assertRaisesRegex(ValueError,'Invalid MEC weight'):
            validate_frame(frame,self.contract,self.refs)

    def test_reference_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); shutil.copy(ROOT/'input_contract.json',p); shutil.copytree(ROOT/'reference',p/'reference')
            ref=p/'reference'/'ALL_VARIABLE_MOMENTS.csv'; ref.write_bytes(ref.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'Reference digest mismatch'):
                load_contract(p)

    def test_raw_file_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'BMX_L.xpt').write_bytes(b'wrong')
            result=run(self.input_path,p/'status.json',p)
            self.assertEqual(result['status'],'FAIL')
            self.assertIn('Raw XPT mismatch',result['error'])


if __name__=='__main__':
    unittest.main()
