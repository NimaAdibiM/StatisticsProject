"""F01--F08: separate sample choices, exact weight partition and nested survey cells.

Tests exercise implementation logic, including deliberately bad/modified values.
Archived Work outputs are comparison evidence, not proof of a native rerun.
"""
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from derive import PHQ,derive_variables,add_sample_flags
from phase1_prepare import Audit,audit_sample,weight_state_masks


def sample_inputs():
    n=5
    d=pd.DataFrame({c:[0.]*n for c in PHQ})
    d['SEQN']=list(range(100,105))
    d['SLQ300']=['22:00','22:00','08:00','22:00','22:00']
    d['SLQ310']=['06:00','23:00','16:00','22:00','06:00']
    d['SLQ320']=['23:00','22:00','20:00','23:00','23:00']
    d['SLQ330']=['07:00','06:00','04:00','07:00','07:00']
    d['SLD012']=[8.,2.,8.,8.,8.]
    d['SLD013']=[8.]*n
    d['RIDAGEYR']=[18.,80.,21.,35.,17.]
    d['RIAGENDR']=[1.,2.,1.,2.,1.]
    d['RIDSTATR']=[2.]*n
    d['WTMEC2YR']=[1.]*n
    d['WTINT2YR']=[2.]*n
    d['SDMVSTRA']=[173.,173.,174.,174.,173.]
    d['SDMVPSU']=[1.,2.,1.,2.,2.]
    d['in_BMX_L']=[True]*n
    d['BMXBMI']=[22.,30.,24.,23.,25.]
    d['OCD150']=[1.,2.,4.,3.,4.]
    d['INDFMPIR']=[1.]*n
    return d


class SampleAndDesignTests(unittest.TestCase):
    def test_f01_screen_age_80_is_80_plus_and_17_excluded(self):
        d=add_sample_flags(derive_variables(sample_inputs()))
        self.assertEqual(d.adult18.tolist(),[True,True,True,True,False])

    def test_f02_f03_main_and_sequential_flow(self):
        d=add_sample_flags(derive_variables(sample_inputs()))
        self.assertEqual(d.sample_main.tolist(),[True,True,True,False,False])
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Path(tmp));audit_sample(d,Path(tmp),a)
            flow=pd.read_csv(Path(tmp)/'sample_flow.csv')
            self.assertEqual(flow.remaining_n.iloc[-1],3)
            self.assertTrue((flow.enter_n==flow.excluded_n+flow.remaining_n).all())
            self.assertTrue((flow.remaining_n.diff().dropna()<=0).all())

    def test_f04_extreme_and_antipodal_are_independent_decisions(self):
        d=add_sample_flags(derive_variables(sample_inputs()))
        self.assertEqual(d.sample_sensitivity_no_clock_extremes.tolist(),[True,False,True,False,False])
        self.assertEqual(d.sample_sensitivity_nonantipodal.tolist(),[True,True,False,False,False])
        self.assertEqual(d.sample_sensitivity_typical_sleep.tolist(),[True,False,False,False,False])
        self.assertEqual(int((d.sample_main & d.midpoint_antipodal).sum()),1)

    def test_f05_bmi_sample_independent_of_PHQ_and_sleep(self):
        a=sample_inputs();orig=add_sample_flags(derive_variables(a))
        self.assertEqual(orig.sample_auxiliary_bmi_adult.tolist(),[True]*4+[False])
        self.assertEqual(orig.sample_auxiliary_bmi_overlap_main.tolist(),[True]*3+[False]*2)
        a.loc[0,'DPQ030']=7.
        a.loc[1,'SLQ310']='99999'
        changed=add_sample_flags(derive_variables(a))
        self.assertEqual(changed.sample_auxiliary_bmi_adult.tolist(),orig.sample_auxiliary_bmi_adult.tolist())
        self.assertNotEqual(changed.sample_main.tolist(),orig.sample_main.tolist())

    def test_f05_bmi_absent_does_not_remove_from_main(self):
        a=sample_inputs();a.loc[0,'BMXBMI']=np.nan
        d=add_sample_flags(derive_variables(a))
        self.assertTrue(d.loc[0,'sample_main'])
        self.assertFalse(d.loc[0,'sample_auxiliary_bmi_adult'])

    def test_f06_weight_categories_exhaustive_and_nonoverlapping(self):
        s=pd.Series([np.nan,0.,1.,-2.,np.inf,-np.inf])
        states=weight_state_masks(s)
        values=np.array([m.to_numpy(dtype=int) for _,m in states])
        self.assertTrue(np.all(values.sum(axis=0)==1))
        self.assertEqual({name:int(m.sum()) for name,m in states},
                         dict(missing=1,zero=1,positive=1,negative=1,nonfinite_nonmissing=2))

    def test_f06_invalid_infinite_weight_fails_even_if_main_excludes(self):
        x=sample_inputs();x.loc[1,'WTMEC2YR']=-np.inf
        d=add_sample_flags(derive_variables(x))
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Path(tmp))
            with self.assertRaisesRegex(ValueError,'no_negative_or_infinite_weights'):
                audit_sample(d,Path(tmp),a)

    def test_f06_zero_MEC_weight_excluded_not_missing(self):
        x=sample_inputs();x.loc[0,'RIDSTATR']=1.;x.loc[0,'WTMEC2YR']=0.
        d=add_sample_flags(derive_variables(x))
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Path(tmp));audit_sample(d,Path(tmp),a)
            weights=pd.read_csv(Path(tmp)/'weight_states.csv')
            z=weights.query("universe=='DEMO' and variable=='WTMEC2YR' and state=='zero'")
            self.assertEqual(int(z.n.iloc[0]),1)
            self.assertFalse(d.loc[0,'sample_main'])

    def test_f07_design_invalid_identifier_fails(self):
        x=sample_inputs();x.loc[1,'SDMVPSU']=3.
        d=add_sample_flags(derive_variables(x))
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Path(tmp))
            with self.assertRaisesRegex(ValueError,'all_design_fields_valid'):
                audit_sample(d,Path(tmp),a)

    def test_f08_counts_nested_psu_cells_and_zero_singletons_full(self):
        d=add_sample_flags(derive_variables(sample_inputs()))
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Path(tmp));audit_sample(d,Path(tmp),a)
            cells=pd.read_csv(Path(tmp)/'survey_design_psu_cells.csv')
            summary=pd.read_csv(Path(tmp)/'survey_design_summary.csv')
            for _,r in summary.iterrows():
                selected=cells[cells.universe==r.universe]
                self.assertEqual(int(selected.n.sum()),int(r.n))
                self.assertEqual(len(selected),int(r.n_stratum_psu_cells))
            self.assertEqual(int(summary.loc[summary.universe=='DEMO','n'].iloc[0]),5)
            self.assertEqual(int(summary.loc[summary.universe=='DEMO','n_stratum_psu_cells'].iloc[0]),4)
            self.assertEqual(int(summary.loc[summary.universe=='DEMO','n_strata'].iloc[0]),2)

    def test_real_work_snapshot_independent_recount(self):
        path=ROOT/'data/processed/delivery_20261103/nhanes_prepared_all.csv.gz'
        if not path.exists():
            self.skipTest('Original Work prepared snapshot absent')
        raw=pd.read_csv(path,keep_default_na=False,na_values=['NA'],low_memory=False)
        d=add_sample_flags(raw)
        self.assertEqual((int(d.adult18.sum()),int(d.sample_main.sum())),(8153,5340))
        self.assertEqual(int(d.sample_sensitivity_no_clock_extremes.sum()),5325)
        self.assertEqual(int(d.sample_sensitivity_nonantipodal.sum()),5338)
        self.assertEqual(int(d.sample_sensitivity_typical_sleep.sum()),5323)
        self.assertEqual(int(d.sample_auxiliary_bmi_adult.sum()),6235)
        self.assertEqual(int(d.sample_auxiliary_bmi_overlap_main.sum()),5293)
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Path(tmp));audit_sample(d,Path(tmp),a)
            s=pd.read_csv(Path(tmp)/'survey_design_summary.csv')
            for universe in ['DEMO','adult18','MEC_positive','main','bmi_adult']:
                row=s[s.universe==universe].iloc[0]
                self.assertEqual(int(row.n_strata),15)
                self.assertEqual(int(row.n_stratum_psu_cells),30)
                self.assertEqual(int(row.n_strata_with_fewer_than_two_psus),0)

if __name__=='__main__':unittest.main()
