"""Independent reference checks for PHQ and circular sleep arithmetic.

The timing reference is computed in integer minutes / half-minutes; it does
not call derive_variables, sleep_period, or signed_circular_hours. Its results
are checked against produced columns rather than inferred from them.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

PHQ = [f'DPQ{i:03d}' for i in range(10, 100, 10)]


def validate_derived_outputs(data: pd.DataFrame) -> list[dict]:
    n = len(data)
    checks: list[dict] = []

    def check(name: str, actual, expected, valid=None, atol=1e-10):
        av = np.asarray(actual, dtype=float)
        ev = np.asarray(expected, dtype=float)
        mask = np.ones(n, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
        equal = np.isclose(av, ev, atol=atol, rtol=0, equal_nan=True)
        checks.append(dict(name=name, ok=bool(equal[mask].all()),
                           mismatch_n=int((mask & ~equal).sum()),
                           n_tested=int(mask.sum())))

                                                                    
    v = data[PHQ].to_numpy(dtype=float)
    score_items = np.isin(v, [0,1,2,3])
    nine = np.where(score_items.all(axis=1), np.where(score_items, v, 0).sum(axis=1), np.nan)
    no_sleep = np.array([i for i, name in enumerate(PHQ) if name != 'DPQ030'])
    eight_valid = score_items[:, no_sleep]
    eight = np.where(eight_valid.all(axis=1),
                     np.where(eight_valid, v[:, no_sleep], 0).sum(axis=1), np.nan)
    check('independent_PHQ9_sum', data['phq9'], nine)
    check('independent_sleep_excluded_8_sum', data['phq_no_sleep8'], eight)
    check('independent_PHQ9_valid_count', data['phq9_n_valid'], score_items.sum(axis=1))
    check('independent_sleep_excluded_8_valid_count', data['phq_no_sleep_n_valid'], eight_valid.sum(axis=1))

    a,b,c,d = [data[name+'_minutes'].to_numpy(dtype=float) for name in
               ('SLQ300','SLQ310','SLQ320','SLQ330')]
    work_valid = np.isfinite(a)&np.isfinite(b)&(a!=b)
    free_valid = np.isfinite(c)&np.isfinite(d)&(c!=d)
    onset_valid = np.isfinite(a)&np.isfinite(c)
    valid = work_valid & free_valid
    work = np.remainder(b-a,1440)
    free = np.remainder(d-c,1440)
                                                                    
    work_mid_2 = np.remainder(2*a+work,2880)
    free_mid_2 = np.remainder(2*c+free,2880)
    expected_onset = np.remainder(c-a+720,1440)-720
    expected_mid = np.remainder(free_mid_2-work_mid_2+1440,2880)-1440
    expected_duration_diff = free-work
                                                                                  
                                                                                    
    predicted_mid = np.remainder(2*expected_onset+expected_duration_diff+1440,2880)-1440
                                                                            
                                                          
    check('independent_work_duration',data['work_duration_clock_h'],np.where(work_valid,work/60,np.nan))
    check('independent_free_duration',data['free_duration_clock_h'],np.where(free_valid,free/60,np.nan))
    check('independent_duration_difference',data['duration_diff_clock_h'],np.where(valid,expected_duration_diff/60,np.nan))
    check('independent_work_midpoint',data['work_midpoint_h'],np.where(work_valid,work_mid_2/120,np.nan))
    check('independent_free_midpoint',data['free_midpoint_h'],np.where(free_valid,free_mid_2/120,np.nan))
    check('independent_onset_difference',data['onset_diff_signed_h'],np.where(onset_valid,expected_onset/60,np.nan))
    check('independent_midpoint_difference',data['midpoint_diff_signed_h'],np.where(valid,expected_mid/120,np.nan))
    check('circular_onset_duration_midpoint_identity',expected_mid,predicted_mid,valid,atol=0)
                                                                         
    implied = np.remainder((data['onset_diff_signed_h'].to_numpy(dtype=float)*2*60)
                            +data['duration_diff_clock_h'].to_numpy(dtype=float)*60+1440,2880)-1440
    check('derived_circular_identity',data['midpoint_diff_signed_h'],implied/120,valid)
    check('independent_midpoint_antipodal',data['midpoint_antipodal'].astype(float),
          (valid & (np.abs(expected_mid)==1440)).astype(float),atol=0)
    check('independent_onset_antipodal',data['onset_antipodal'].astype(float),
          (onset_valid & (np.abs(expected_onset)==720)).astype(float),atol=0)
    return checks
