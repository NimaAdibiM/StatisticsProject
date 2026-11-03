"""Pure research-variable transformations. Raw columns never overwritten."""
import math
import re
import numpy as np
import pandas as pd

PHQ = [f'DPQ{i:03d}' for i in range(10,100,10)]
CLOCKS = ['SLQ300','SLQ310','SLQ320','SLQ330']


def parse_clock(value):
    """Return (minutes since midnight, status); 24:00 is invalid, 00:00 valid."""
    if value is None or pd.isna(value) or str(value).strip()=='': return math.nan,'blank'
    s=str(value).strip()
    if s=='77777': return math.nan,'refused'
    if s=='99999': return math.nan,'dont_know'
    if not re.fullmatch(r'\d{2}:\d{2}',s): return math.nan,'invalid'
    h,m=map(int,s.split(':'))
    if h>23 or m>59: return math.nan,'invalid'
    return h*60+m,'valid'


def signed_circular_hours(later, earlier):
    """Shortest signed later-minus-earlier displacement, [-12,12).

    Exactly antipodal 12h is mapped to -12 by convention; separately flag ties.
    """
    return ((later-earlier+12)%24)-12


def sleep_period(bed, wake):
    """Forward main-sleep interval modulo 24. Equal endpoints are ambiguous 0/24.

    Return duration hours and circular midpoint hours; equal endpoints -> missing.
    """
    if not (math.isfinite(bed) and math.isfinite(wake)) or bed==wake:
        return math.nan,math.nan
    duration=(wake-bed)%1440
    return duration/60, ((bed+duration/2)%1440)/60


def duration_bounds(value):
    """(infimum, supremum, status). Bounds are envelopes, not imputed observations.

    2 -> [0,3) and 14 -> [14,24); 24h is a model ceiling for a daily main period.
    Interior values are CDC half-hour rounded, giving a conservative +/-0.25h
    envelope. Endpoints are stored as envelopes with open limits documented.
    """
    if pd.isna(value): return math.nan,math.nan,'missing'
    if value==2: return 0.,3.,'low_censored'
    if value==14: return 14.,24.,'high_censored'
    if 3<=value<=13.5 and value*2==int(value*2):
        return value-.25, value+.25,'rounded'
    return math.nan,math.nan,'invalid'


def derive_variables(df):
    out=df.copy(); extra={}
    valid=out[PHQ].where(out[PHQ].isin([0,1,2,3]))
    extra['phq9_n_valid']=valid.notna().sum(axis=1)
    extra['phq9']=valid.sum(axis=1,min_count=9)
    no_sleep=[c for c in PHQ if c!='DPQ030']
    extra['phq_no_sleep_n_valid']=valid[no_sleep].notna().sum(axis=1)
    extra['phq_no_sleep8']=valid[no_sleep].sum(axis=1,min_count=8)
    for c in CLOCKS:
        parsed=out[c].map(parse_clock)
        extra[c+'_minutes']=parsed.map(lambda x:x[0])
        extra[c+'_parse_status']=parsed.map(lambda x:x[1])
    for tag,b,w,sld in [('work','SLQ300','SLQ310','SLD012'),('free','SLQ320','SLQ330','SLD013')]:
        bed=extra[b+'_minutes']; wake=extra[w+'_minutes']
        periods=[sleep_period(x,y) for x,y in zip(bed,wake)]
        extra[tag+'_duration_clock_h']=pd.Series([x[0] for x in periods],index=out.index)
        extra[tag+'_midpoint_h']=pd.Series([x[1] for x in periods],index=out.index)
        extra[tag+'_equal_endpoints']=bed.notna() & wake.notna() & bed.eq(wake)
        eq=extra[tag+'_equal_endpoints']
        extra[tag+'_duration_equal_as0_h']=extra[tag+'_duration_clock_h'].mask(eq,0.)
        extra[tag+'_duration_equal_as24_h']=extra[tag+'_duration_clock_h'].mask(eq,24.)
        extra[tag+'_midpoint_equal_as0_h']=extra[tag+'_midpoint_h'].mask(eq,bed/60)
        extra[tag+'_midpoint_equal_as24_h']=extra[tag+'_midpoint_h'].mask(eq,(bed/60+12)%24)
        bounds=out[sld].map(duration_bounds)
        for k,suffix in enumerate(['lo_h','hi_h','status']):extra[tag+'_duration_'+suffix]=bounds.map(lambda x:x[k])
                                                                                             
        extra[tag+'_duration_released_h']=out[sld].where(bounds.map(lambda x:x[2]).eq('rounded'))
        extra[tag+'_duration_censored']=out[sld].isin([2,14])
        extra[tag+'_duration_clock_extreme']=extra[tag+'_duration_clock_h'].lt(3) | extra[tag+'_duration_clock_h'].ge(14)
        extra[tag+'_duration_disagreement_h']=extra[tag+'_duration_clock_h']-extra[tag+'_duration_released_h']
    x=pd.DataFrame(extra,index=out.index)
    x['duration_diff_clock_h']=x.free_duration_clock_h-x.work_duration_clock_h
    x['duration_diff_released_h']=x.free_duration_released_h-x.work_duration_released_h
    x['duration_diff_lo_h']=x.free_duration_lo_h-x.work_duration_hi_h
    x['duration_diff_hi_h']=x.free_duration_hi_h-x.work_duration_lo_h
                                                                                 
    for name,low,high in [('boundary',3.,14.),('midrange',1.5,19.),('wide',0.,24.)]:
        work=out.SLD012.replace({2:low,14:high}); free=out.SLD013.replace({2:low,14:high})
        work=work.where(x.work_duration_status.isin(['rounded','low_censored','high_censored']))
        free=free.where(x.free_duration_status.isin(['rounded','low_censored','high_censored']))
        x['duration_diff_scenario_'+name+'_h']=free-work
    for mode in ['0','24']:
        x['duration_diff_equal_as'+mode+'_h']=x['free_duration_equal_as'+mode+'_h']-x['work_duration_equal_as'+mode+'_h']
        x['midpoint_diff_equal_as'+mode+'_h']=signed_circular_hours(x['free_midpoint_equal_as'+mode+'_h'],x['work_midpoint_equal_as'+mode+'_h'])
                                                                            
                                                                       
                                                                             
    x['onset_diff_raw_h']=(x.SLQ320_minutes-x.SLQ300_minutes)/60
    x['onset_diff_signed_h']=signed_circular_hours(
        x.SLQ320_minutes/60, x.SLQ300_minutes/60)
    x['onset_diff_abs_h']=x.onset_diff_signed_h.abs()
    x['onset_antipodal']=np.isclose(x.onset_diff_signed_h.abs(),12,atol=1e-10,rtol=0)
    x['midpoint_diff_raw_h']=x.free_midpoint_h-x.work_midpoint_h
    x['midpoint_diff_signed_h']=signed_circular_hours(x.free_midpoint_h,x.work_midpoint_h)
    x['midpoint_diff_abs_h']=x.midpoint_diff_signed_h.abs()
    x['midpoint_antipodal']=np.isclose(x.midpoint_diff_signed_h.abs(),12,atol=1e-10,rtol=0)
                                                                                       
    x['employed_last_week']=out.OCD150.map({1:True,2:True,3:False,4:False}).astype('boolean')
    x['income_valid']=out.INDFMPIR.between(0,5)
    return pd.concat([out,x],axis=1)


def add_sample_flags(d):
    d=d.copy()
    d['adult18']=d.RIDAGEYR.ge(18) & d.RIDAGEYR.le(80)
    d['mec_weight_positive']=d.WTMEC2YR.gt(0) & np.isfinite(d.WTMEC2YR)
    d['design_valid']=d.SDMVSTRA.notna() & d.SDMVSTRA.mod(1).eq(0) & d.SDMVSTRA.gt(0) & d.SDMVPSU.isin([1,2])
    d['demographic_valid']=d.RIDAGEYR.between(18,80) & d.RIAGENDR.isin([1,2])
    d['clock_complete']=d[[c+'_minutes' for c in CLOCKS]].notna().all(axis=1)
    d['clock_unambiguous']=d.clock_complete & ~d.work_equal_endpoints & ~d.free_equal_endpoints
    d['sample_main']=d.adult18 & d.demographic_valid & d.mec_weight_positive & d.design_valid & d.phq9.notna() & d.clock_unambiguous
    d['sample_main_no_sleep8']=d.sample_main & d.phq_no_sleep8.notna()
    d['sample_sensitivity_no_sleep8_available']=d.adult18 & d.demographic_valid & d.mec_weight_positive & d.design_valid & d.phq_no_sleep8.notna() & d.clock_unambiguous
    d['sample_sensitivity_income']=d.sample_main & d.income_valid
    d['sample_sensitivity_employment_known']=d.sample_main & d.employed_last_week.notna()
    d['sample_sensitivity_employed']=d.sample_main & d.employed_last_week.eq(True).fillna(False)
                                                                                
                                                       
    d['sample_sensitivity_no_clock_extremes']=(d.sample_main &
        ~d.work_duration_clock_extreme & ~d.free_duration_clock_extreme)
    d['sample_sensitivity_nonantipodal']=(d.sample_main & ~d.midpoint_antipodal)
    d['sample_sensitivity_typical_sleep']=(d.sample_sensitivity_no_clock_extremes &
        d.sample_sensitivity_nonantipodal)
                                                                                   
                                                                          
    bmi=d.get('BMXBMI',pd.Series(np.nan,index=d.index))
    bmi_present=d.get('in_BMX_L',pd.Series(False,index=d.index))
    d['sample_auxiliary_bmi_adult']=(d.adult18 & d.mec_weight_positive &
        d.design_valid & bmi_present & bmi.gt(0) & np.isfinite(bmi))
    d['sample_auxiliary_bmi_overlap_main']=(d.sample_auxiliary_bmi_adult & d.sample_main)
    d['sample_sensitivity_duration_available']=d.adult18 & d.demographic_valid & d.mec_weight_positive & d.design_valid & d.phq9.notna() & d.duration_diff_released_h.notna()
    d['sample_sensitivity_interval_available']=d.adult18 & d.demographic_valid & d.mec_weight_positive & d.design_valid & d.phq9.notna() & d.duration_diff_lo_h.notna()
    return d
