"""Integration checks against the real attached data and latest successful run.

These tests FAIL with an actionable error if raw files or outputs are missing;
no silent skip, no artificial success from unexecuted integration checks.
"""
from pathlib import Path
import hashlib
import json
import sys
import unittest
import numpy as np
import pandas as pd
import pyreadstat

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from derive import PHQ


class RealOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pointer=ROOT/'reports/phase1/preparation/latest.json'
        if not pointer.exists():raise RuntimeError('Run src/phase1_prepare.py before integration tests')
        cls.ptr=json.loads(pointer.read_text());cls.report=ROOT/cls.ptr['report'];cls.processed=ROOT/cls.ptr['processed']
        cls.d=pd.read_csv(cls.processed/'nhanes_prepared_all.csv.gz',float_precision='round_trip',keep_default_na=False,na_values=['NA'])
        cls.sources={f:pyreadstat.read_xport(str(ROOT/'data/raw'/f'{f}.xpt'),encoding='WINDOWS-1252')[0] for f in ['DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L']}
    def test_real_file_shapes(self):
        self.assertEqual({f:d.shape for f,d in self.sources.items()},dict(DEMO_L=(11933,27),SLQ_L=(8501,7),DPQ_L=(6337,11),OCQ_L=(8501,6),BMX_L=(8860,22)))
    def test_no_failed_check_in_completed_run(self):
        checks=pd.read_csv(self.report/'checks.csv');self.assertFalse(checks.status.eq('FAIL').any())
        self.assertEqual(json.loads((self.report/'summary.json').read_text())['status'],'PASS_WITH_WARNINGS')
    def test_every_raw_value_preserved_on_master(self):
        target=self.d.set_index('SEQN')
        for f,source in self.sources.items():
            original=source.set_index('SEQN');aligned=target.loc[original.index,original.columns]
            for c in original:
                with self.subTest(file=f,variable=c):
                    a=original[c];b=aligned[c]
                    if pd.api.types.is_numeric_dtype(a):np.testing.assert_array_equal(a.to_numpy(),b.to_numpy())
                    else:self.assertEqual(a.tolist(),b.tolist())
    def test_complete_master_and_adults(self):
        d=self.d;self.assertEqual(len(d),11933);self.assertTrue(d.SEQN.is_unique);self.assertEqual(d.adult18.sum(),8153)
        a=pd.read_csv(self.processed/'nhanes_prepared_adult18.csv.gz');self.assertEqual(set(a.SEQN),set(d.loc[d.adult18,'SEQN']))
    def test_real_zero_counts_and_missing_not_conflated(self):
        d=self.d;self.assertEqual(d.WTMEC2YR.eq(0).sum(),3073);self.assertEqual(d.WTMEC2YR.isna().sum(),0)
        self.assertEqual(d.DPQ010.eq(0).sum(),3703);self.assertEqual(d.DPQ010.isna().sum(),6414)
        self.assertEqual(d.INDFMPIR.eq(0).sum(),100)
    def test_independent_manual_PHQ_loop(self):
        raw=self.sources['DPQ_L'];expected={}
        for row in raw.itertuples(index=False):
            scores=[getattr(row,c) for c in PHQ]
            expected[row.SEQN]=sum(scores) if all(v in [0,1,2,3] for v in scores) else np.nan
        a=self.d.set_index('SEQN').loc[list(expected),'phq9'].to_numpy();b=np.array(list(expected.values()))
        np.testing.assert_array_equal(a,b)
    def test_manual_clock_difference_selected_real_rows(self):
        d=self.d.set_index('SEQN')
                                                                       
        self.assertEqual(d.at[130378,'work_duration_clock_h'],9.5)
        self.assertEqual(d.at[130378,'free_duration_clock_h'],9.)
        self.assertEqual(d.at[130378,'duration_diff_clock_h'],-.5)
        self.assertEqual(d.at[130378,'midpoint_diff_signed_h'],2.25)
    def test_main_flag_independent_boolean_definition(self):
        d=self.d
                                                                           
        expected=(d.RIDAGEYR>=18)&(d.RIDAGEYR<=80)&d.RIAGENDR.isin([1,2])&(d.WTMEC2YR>0)&d.SDMVSTRA.notna()&d.SDMVPSU.isin([1,2])&d.phq9.notna()
        for c in ['SLQ300','SLQ310','SLQ320','SLQ330']:expected &= d[c].str.fullmatch(r'\d{2}:\d{2}',na=False)
        expected &= d.SLQ300.ne(d.SLQ310)&d.SLQ320.ne(d.SLQ330)
        self.assertEqual(expected.tolist(),d.sample_main.tolist());self.assertEqual(int(expected.sum()),5340)
    def test_design_preserved_in_full_base(self):
        demo=self.sources['DEMO_L'];self.assertEqual(self.d.SDMVSTRA.nunique(),15)
        for c in ['WTMEC2YR','SDMVSTRA','SDMVPSU']:np.testing.assert_array_equal(self.d[c],demo[c])
    def test_no_interval_code_treated_as_exact_released_duration(self):
        for tag,c in [('work','SLD012'),('free','SLD013')]:
            self.assertTrue(self.d.loc[self.d[c].isin([2,14]),tag+'_duration_released_h'].isna().all())
    def test_report_numerators_denominators(self):
        for name in ['raw_quality','merged_quality']:
            t=pd.read_csv(self.report/(name+'.csv'));np.testing.assert_allclose(t.percent,100*t.n/t.denominator,rtol=1e-12)
            groups=['file','variable']+(['universe'] if name=='merged_quality' else [])
            for _,g in t.groupby(groups):self.assertEqual(g.n.sum(),g.denominator.iloc[0])
    def test_output_hashes(self):
        s=json.loads((self.report/'summary.json').read_text())
        for artifact in s['prepared']:self.assertEqual(hashlib.sha256((ROOT/artifact['path']).read_bytes()).hexdigest(),artifact['sha256'])


if __name__=='__main__':unittest.main()
