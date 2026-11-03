"""Independent boundary, contract, and adversarial tests; stdlib unittest."""
import contextlib
import io
import math
from pathlib import Path
import struct
import shutil
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from derive import PHQ,CLOCKS,parse_clock,sleep_period,signed_circular_hours,duration_bounds,derive_variables,add_sample_flags
from xpt_audit import ibm64,read_xpt_independent
from cdc_codebook import parse_codebook
from phase1_prepare import left_join,validate_id,code_mask,basic_status,eligibility,run


def cases(n=1):
    x=pd.DataFrame({c:[0.]*n for c in PHQ})
    for c,v in zip(CLOCKS,['23:00','07:00','01:00','09:30']):x[c]=v
    for c,v in dict(SLD012=8.,SLD013=8.5,OCD150=1.,INDFMPIR=0.,RIDAGEYR=18.,RIAGENDR=1.,WTMEC2YR=1.,SDMVSTRA=173.,SDMVPSU=1.).items():x[c]=v
    return x


class ClockTests(unittest.TestCase):
    def test_midnight_is_observed_zero(self):self.assertEqual(parse_clock('00:00'),(0,'valid'))
    def test_last_minute_valid(self):self.assertEqual(parse_clock('23:59'),(1439,'valid'))
    def test_invalid_bounds_and_syntax(self):
        for s in ['24:00','12:60','-1:00','7:00','12.30','12:30:00','abc','00000']:
            with self.subTest(s=s):self.assertEqual(parse_clock(s)[1],'invalid')
    def test_special_strings_and_blanks(self):
        for v,expected in [('77777','refused'),('99999','dont_know'),('', 'blank'),('  ','blank'),(None,'blank'),(np.nan,'blank')]:
            with self.subTest(v=v):self.assertEqual(parse_clock(v)[1],expected)
    def test_overnight_and_day_sleep(self):
        self.assertEqual(sleep_period(23*60,7*60),(8.,3.))
        self.assertEqual(sleep_period(8*60,16*60),(8.,12.))
        self.assertEqual(sleep_period(0,6*60),(6.,3.))
    def test_equal_endpoints_missing(self):self.assertTrue(all(math.isnan(x) for x in sleep_period(0,0)))
    def test_missing_endpoint_propagates(self):self.assertTrue(all(math.isnan(x) for x in sleep_period(np.nan,420)))
    def test_circular_difference_across_midnight(self):
        self.assertEqual(signed_circular_hours(.5,23.5),1.)
        self.assertEqual(signed_circular_hours(23.5,.5),-1.)
        self.assertEqual(signed_circular_hours(12.,0.),-12.)
        self.assertEqual(signed_circular_hours(0.,12.),-12.)
    def test_circular_full_rotation_invariance(self):
        for shift in [0.,1.,7.25,23.]:
            self.assertEqual(signed_circular_hours((.5+shift)%24,(23.5+shift)%24),1.)
    def test_signed_duration_and_midpoint_known_answer(self):
        d=derive_variables(cases());self.assertEqual(d.at[0,'duration_diff_clock_h'],.5)
        self.assertEqual(d.at[0,'midpoint_diff_signed_h'],2.25)
    def test_equal_endpoint_scenarios(self):
        x=cases();x['SLQ320']='06:00';x['SLQ330']='06:00';d=derive_variables(x)
        self.assertTrue(math.isnan(d.at[0,'free_duration_clock_h']))
        self.assertEqual(d.at[0,'free_duration_equal_as0_h'],0.)
        self.assertEqual(d.at[0,'free_duration_equal_as24_h'],24.)
        self.assertEqual(d.at[0,'free_midpoint_equal_as0_h'],6.)
        self.assertEqual(d.at[0,'free_midpoint_equal_as24_h'],18.)
    def test_antipodal_flag(self):
        x=cases();x['SLQ300']='20:00';x['SLQ310']='04:00';x['SLQ320']='08:00';x['SLQ330']='16:00'
        d=derive_variables(x);self.assertTrue(d.at[0,'midpoint_antipodal']);self.assertEqual(d.at[0,'midpoint_diff_signed_h'],-12.)


class ScoreAndIntervalTests(unittest.TestCase):
    def test_zero_score_not_missing(self):
        d=derive_variables(cases());self.assertEqual(d.at[0,'phq9'],0);self.assertEqual(d.at[0,'phq_no_sleep8'],0)
    def test_max_scores(self):
        x=cases();x[PHQ]=3;d=derive_variables(x);self.assertEqual(d.at[0,'phq9'],27);self.assertEqual(d.at[0,'phq_no_sleep8'],24)
    def test_each_missing_refused_unknown_invalid_prevents_phq9(self):
        for c in PHQ:
            for bad in [np.nan,7.,9.,4.,-.1,.5]:
                with self.subTest(c=c,bad=bad):
                    x=cases();x[c]=bad;self.assertTrue(math.isnan(derive_variables(x).at[0,'phq9']))
    def test_no_sleep_score_excludes_sleep_only(self):
        x=cases();x['DPQ030']=9;d=derive_variables(x)
        self.assertEqual(d.at[0,'phq_no_sleep8'],0);self.assertTrue(math.isnan(d.at[0,'phq9']))
        x['DPQ090']=9;self.assertTrue(math.isnan(derive_variables(x).at[0,'phq_no_sleep8']))
    def test_DPQ100_not_in_score(self):
        x=cases();x['DPQ100']=9;self.assertEqual(derive_variables(x).at[0,'phq9'],0)
    def test_interval_codes_not_exact(self):
        self.assertEqual(duration_bounds(2),(0.,3.,'low_censored'))
        self.assertEqual(duration_bounds(14),(14.,24.,'high_censored'))
        self.assertEqual(duration_bounds(3),(2.75,3.25,'rounded'))
        self.assertEqual(duration_bounds(13.5),(13.25,13.75,'rounded'))
        for bad in [0,1,2.5,3.1,13.75,77,99]:self.assertEqual(duration_bounds(bad)[2],'invalid')
    def test_interval_difference_and_explicit_scenarios(self):
        x=cases();x['SLD012']=2.;x['SLD013']=14.;d=derive_variables(x)
        self.assertTrue(math.isnan(d.at[0,'duration_diff_released_h']))
        self.assertEqual(d.at[0,'duration_diff_lo_h'],11.)
        self.assertEqual(d.at[0,'duration_diff_hi_h'],24.)
        self.assertEqual(d.at[0,'duration_diff_scenario_boundary_h'],11.)
        self.assertEqual(d.at[0,'duration_diff_scenario_midrange_h'],17.5)
        self.assertEqual(d.at[0,'duration_diff_scenario_wide_h'],24.)
    def test_clock_preserved_despite_censored_summary(self):
        x=cases();x['SLD012']=14.;d=derive_variables(x)
        self.assertEqual(d.at[0,'work_duration_clock_h'],8.);self.assertTrue(math.isnan(d.at[0,'work_duration_released_h']))
    def test_raw_columns_unchanged(self):
        x=cases();x['DPQ030']=7.;x['SLQ300']='77777';before=x.copy(deep=True);d=derive_variables(x)
        pd.testing.assert_frame_equal(x,before);pd.testing.assert_frame_equal(d[x.columns],before)


class SampleAndJoinTests(unittest.TestCase):
    def test_age_weight_design_boundaries(self):
        x=cases(9);x['RIDAGEYR']=[17,18,80,81,18,18,18,18,np.nan]
        x.loc[4,'WTMEC2YR']=0.;x.loc[5,'WTMEC2YR']=np.nan;x.loc[6,'SDMVPSU']=3.;x.loc[7,'SDMVSTRA']=np.nan
        d=add_sample_flags(derive_variables(x));self.assertEqual(d.sample_main.tolist(),[False,True,True,False,False,False,False,False,False])
    def test_income_zero_valid_and_aux_absence_not_gate(self):
        x=cases();x['OCD150']=np.nan;x['BMXBMI']=np.nan;d=add_sample_flags(derive_variables(x))
        self.assertTrue(d.at[0,'sample_main']);self.assertTrue(d.at[0,'sample_sensitivity_income'])
        self.assertFalse(d.at[0,'sample_sensitivity_employed'])
    def test_master_preserving_left_join(self):
        a=pd.DataFrame({'SEQN':[3.,1.,2.],'a':[1,2,3]});b=pd.DataFrame({'SEQN':[1.,3.],'b':[4,5]})
        d=left_join(a,b,'X');self.assertEqual(d.SEQN.tolist(),[3,1,2]);self.assertEqual(d.in_X.tolist(),[True,True,False]);self.assertTrue(pd.isna(d.at[2,'b']))
    def test_duplicate_keys_fail_even_distinct_payload(self):
        a=pd.DataFrame({'SEQN':[1.,2.]});b=pd.DataFrame({'SEQN':[1.,1.],'b':[0.,1.]})
        with self.assertRaises(ValueError):left_join(a,b,'X')
    def test_invalid_keys_fail(self):
        for key in [np.nan,0,-1,.5,np.inf]:
            with self.subTest(key=key):self.assertFalse(validate_id(pd.DataFrame({'SEQN':[key]})))
    def test_overlapping_columns_fail(self):
        with self.assertRaises(ValueError):left_join(pd.DataFrame({'SEQN':[1.],'a':[0]}),pd.DataFrame({'SEQN':[1.],'a':[1]}),'X')
    def test_code_seven_can_mean_other_not_refusal(self):
        spec=parse_codebook(ROOT/'docs/cdc/OCQ_L.htm')['OCQ383']
        self.assertEqual(basic_status(pd.Series([7.,77.,99.,np.nan]),spec).tolist(),['valid','refused','dont_know','missing'])
    def test_character_special_codes_not_numeric(self):
        s=pd.Series(['77777','99999','00:00',''])
        self.assertEqual(code_mask(s,{'code':'77777','description':'Refused'}).tolist(),[True,False,False,False])
    def test_occupation_skip_and_unknown(self):
        x=cases(5);x['RIDSTATR']=2;x['OCD150']=[1.,2.,3.,4.,9.];x['OCQ180']=[40.,np.nan,np.nan,np.nan,np.nan]
        self.assertEqual(eligibility(x,'OCQ_L','OCQ180').tolist(),['in_scope','routing_not_applicable','routing_not_applicable','routing_not_applicable','routing_unknown'])
        self.assertEqual(eligibility(x,'OCQ_L','OCQ210').tolist(),['routing_not_applicable','in_scope','routing_not_applicable','routing_not_applicable','routing_unknown'])


class BinaryAndReferenceTests(unittest.TestCase):
    def test_known_IBM_vectors(self):
        for raw,value in [('0000000000000000',0.),('8000000000000000',0.),('4110000000000000',1.),('c110000000000000',-1.),('4080000000000000',.5),('4120000000000000',2.)]:
            with self.subTest(raw=raw):self.assertEqual(ibm64(bytes.fromhex(raw)),(value,None))
    def test_all_SAS_missing_tags_distinct_from_zero(self):
        for tag in '._ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            v,t=ibm64(tag.encode()+b'\0'*7);self.assertTrue(math.isnan(v));self.assertEqual(t,tag)
    def test_synthetic_transport_zero_missing_character_padding(self):
                                                                             
        b=bytearray(b' '*640)
        for offset,text in [(0,b'HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!'),(240,b'HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!'),(320,b'HEADER RECORD*******DSCRPTR HEADER RECORD!!!!!!!'),(560,b'HEADER RECORD*******NAMESTR HEADER RECORD!!!!!!!')]:b[offset:offset+len(text)]=text
        b[315:318]=b'140';b[614:618]=b'0003';b[400:424]=b'SAS     FIXTURE SASDATA ';descriptors=bytearray()
        for kind,width,num,name,pos in [(1,8,1,'SEQN',0),(1,8,2,'VALUE',8),(2,5,3,'CLOCK',16)]:
            z=bytearray(140);z[:8]=struct.pack('>hhhh',kind,0,width,num);z[8:16]=name.encode().ljust(8);z[16:56]=name.encode().ljust(40);z[84:88]=struct.pack('>i',pos);descriptors+=z
        b+=descriptors;b+=b' '*((-len(b))%80)
        b+=b'HEADER RECORD*******OBS     HEADER RECORD!!!!!!!'.ljust(80)
        b+=bytes.fromhex('4110000000000000')+bytes(8)+b'00:00'
        b+=bytes.fromhex('4120000000000000')+b'.'+bytes(7)+b'     '
        b+=b' '*((-len(b))%80)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'fixture.xpt';p.write_bytes(b);d,_,tags=read_xpt_independent(p)
            self.assertEqual(d['SEQN'],[1.,2.]);self.assertEqual(d['VALUE'][0],0.);self.assertTrue(math.isnan(d['VALUE'][1]));self.assertEqual(d['CLOCK'],['00:00','']);self.assertEqual(tags['VALUE'],{'.':1})
            p.write_bytes(b[:-1]);
            with self.assertRaises(ValueError):read_xpt_independent(p)
    def test_official_codebook_fixture_counts_and_doc_only_check_item(self):
        b=parse_codebook(ROOT/'docs/cdc/SLQ_L.htm')
        self.assertEqual(sum(r['count'] for r in b['SLD012']['frequencies']),8501)
        self.assertEqual([r['count'] for r in b['SLQ300']['frequencies'] if r['code']=='77777'],[6])
        b=parse_codebook(ROOT/'docs/cdc/OCQ_L.htm');self.assertEqual(b['OCQ200']['frequencies'],[])
    def test_missing_raw_input_returns_failure(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stderr(io.StringIO()):
            code=run(Path(tmp),'test_failure')
            self.assertEqual(code,1)
            self.assertTrue((Path(tmp)/'reports/phase1/preparation/test_failure/failure.txt').is_file())
            self.assertFalse((Path(tmp)/'reports/phase1/preparation/latest.json').exists())
    def test_corrupt_raw_bytes_rejected_without_prepared_output(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stderr(io.StringIO()):
            dest=Path(tmp)
            shutil.copytree(ROOT/'data/raw',dest/'data/raw')
            shutil.copy(ROOT/'data/SHA256SUMS.txt',dest/'data/SHA256SUMS.txt')
            shutil.copytree(ROOT/'docs/cdc',dest/'docs/cdc')
                                                                         
                                                                             
            shutil.copytree(ROOT/'reports/phase1/source_checks',dest/'reports/phase1/source_checks')
            shutil.copy(ROOT/'requirements.txt',dest/'requirements.txt')
            p=dest/'data/raw/DEMO_L.xpt';b=bytearray(p.read_bytes());b[-1]^=1;p.write_bytes(b)
            self.assertEqual(run(dest,'corruption_test'),1)
            report=dest/'reports/phase1/preparation/corruption_test'
            c=pd.read_csv(report/'checks.csv')
            self.assertEqual(c.iloc[-1]['control'],'DEMO_L_CDC_archived_HTTP_evidence')
            self.assertEqual(c.iloc[-1]['status'],'FAIL')
            self.assertFalse((dest/'data/processed').exists())
            self.assertFalse((dest/'reports/phase1/preparation/latest.json').exists())
    def test_run_name_no_path_traversal(self):
        with self.assertRaises(ValueError):run(ROOT,'../bad')


if __name__=='__main__':unittest.main()
