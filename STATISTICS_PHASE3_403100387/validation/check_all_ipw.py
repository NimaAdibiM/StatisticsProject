"""Run all Newton validations rather than the five originally approved fixtures.
Read-only audit of existing results, no production changes."""
from pathlib import Path
import argparse
import importlib.util
import numpy as np
import pandas as pd
import json
import sys
import time
parser = argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--results',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args = parser.parse_args()
root = args.output.resolve()
root.mkdir(parents=True,exist_ok=True)
repo = Path(__file__).resolve().parents[1]
source = repo / 'tests/reference.py'
sp = importlib.util.spec_from_file_location('reference_oracle', source)
ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)
data = args.data.resolve()
master = data / 'processed/local_20261103T142809_850028Z/nhanes_prepared_all.csv.gz'
out = args.results.resolve()
spec = json.loads((repo/'config/frozen.json').read_text())
spec['ipw_check_draws'] = list(range(1,5001))
x,a,ph,z = ref.rebuild_raw(data/'raw', master)
strata=x.groupby('SDMVSTRA')['SDMVPSU'].unique()
cache={}
def fetch(k):
    if k not in cache:cache[k]=pd.read_csv(out/(k+'.csv'),float_precision='round_trip')
    return cache[k]
results=[]
def check(label, actual, expected, atol=None):
    v=np.asarray(actual,float); w=np.asarray(expected,float)
    tol=spec['atol'] if atol is None else atol
    rtol=spec['rtol'] if atol is None else 0
    passed=v.shape==w.shape and np.isfinite(v).all() and np.allclose(v,w,atol=tol,rtol=rtol)
    results.append(dict(check=label,count=int(v.size),max_abs_error=float(np.max(abs(v-w))),atol=tol,rtol=rtol,status='PASS' if passed else 'FAIL'))
    if label.startswith('Newton/effects/'):
        i=int(label.split('/')[-1])
        if i%500==0:print(f'Newton {i}/5000; {sum(t["status"]=="FAIL" for t in results)} discrepancies',flush=True)
start=time.monotonic()
ref.validate_draws(fetch,a,z,strata,check,spec)
tab=pd.DataFrame(results); tab.to_csv(root/'expanded_ipw_oracle.csv',index=False)
n=tab[tab.check.str.startswith('Newton/effects/')]; p=tab[tab.check.str.startswith('Newton/pmin/')]
summary=dict(status='PASS' if tab.status.eq('PASS').all() else 'FAIL',newton_refits=len(n)-1,base_fit_checked=True,blocks=len(tab),numbers=int(tab['count'].sum()),effect_values_checked=int(n['count'].sum()),probability_min_values_checked=int(p['count'].sum()),max_absolute_effect_error=float(n.max_abs_error.max()),max_absolute_min_probability_error=float(p.max_abs_error.max()),failures=tab.loc[tab.status=='FAIL','check'].tolist(),seconds=round(time.monotonic()-start,2))
(root/'expanded_ipw_oracle.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)
sys.exit(0 if summary['status']=='PASS' else 1)
