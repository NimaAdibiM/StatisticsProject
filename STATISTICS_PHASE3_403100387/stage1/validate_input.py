import argparse
import gzip
import hashlib
import io
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not bool(condition):
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_contract(root=ROOT):
    contract = json.loads((root / 'input_contract.json').read_text(encoding='utf-8'))
    refs = {}
    for name, digest in contract['reference_sha256'].items():
        data = (root / 'reference' / name).read_bytes()
        require(sha(data) == digest, f'Reference digest mismatch: {name}')
        refs[name] = json.loads(data) if name.endswith('.json') else pd.read_csv(io.BytesIO(data))
    return contract, refs


def load_data(path, contract):
    compressed = Path(path).read_bytes()
    payload = gzip.decompress(compressed)
    require(sha(payload) == contract['sha256_csv_payload'], 'CSV payload SHA-256 mismatch; stop and confirm input version')
    return pd.read_csv(io.BytesIO(payload), low_memory=False), {
        'gzip_sha256': sha(compressed), 'csv_payload_sha256': sha(payload),
        'gzip_bytes_match': sha(compressed) == contract['sha256_gzip'], 'csv_payload_match': True}


def rebuild(df):
    ids = df.SEQN.to_numpy()
    require(np.isfinite(ids).all() and (ids == np.floor(ids)).all() and len(np.unique(ids)) == len(ids), 'Invalid or duplicate SEQN')
    age = df.RIDAGEYR.to_numpy()
    sex = df.RIAGENDR.to_numpy()
    w = df.WTMEC2YR.to_numpy()
    strata = df.SDMVSTRA.to_numpy()
    psu = df.SDMVPSU.to_numpy()
    require(np.isfinite(w).all() and (w >= 0).all(), 'Invalid MEC weight')
    require(np.isfinite(strata).all() and np.isfinite(psu).all() and (strata == np.floor(strata)).all() and (psu == np.floor(psu)).all(), 'Invalid survey design ID')
    design = w > 0
    adult = np.isfinite(age) & (age >= 18) & np.isin(sex, [1, 2])
    q = df[[f'DPQ{i:03d}' for i in range(10, 100, 10)]].to_numpy(dtype=float)
    item_valid = np.isin(q, [0, 1, 2, 3])
    phq_valid = item_valid.all(axis=1)
    y = np.where(phq_valid, q.sum(axis=1), np.nan)
    y8 = np.where(phq_valid, np.delete(q, 2, axis=1).sum(axis=1), np.nan)
    times = []
    for name in ['SLQ300', 'SLQ310', 'SLQ320', 'SLQ330']:
        val = df[name].astype('string')
        valid = val.str.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]').fillna(False)
        mins = pd.to_numeric(val.where(valid).str[:2], errors='coerce') * 60 + pd.to_numeric(val.where(valid).str[3:], errors='coerce')
        times.append(mins.to_numpy(dtype=float, na_value=np.nan))
    st, en, sf, ef = times
    wd, fd = (en-st) % 1440, (ef-sf) % 1440
    clock_valid = np.isfinite(wd) & np.isfinite(fd) & (wd > 0) & (fd > 0)
    delta_d = (fd-wd)/60
    delta_m = ((2*sf+fd-2*st-wd+1440) % 2880-1440)/120
    delta_d = np.where(clock_valid, delta_d, np.nan)
    delta_m = np.where(clock_valid, delta_m, np.nan)
    main = adult & design & phq_valid & clock_valid
    employed = main & df.OCD150.isin([1, 2]).to_numpy()
    return dict(ids=ids, adult=adult, design=design, phq_valid=phq_valid,
                item_count=item_valid.sum(axis=1), clock_valid=clock_valid, main=main, employed=employed,
                Y=y, Y8=y8, D=np.abs(delta_d), M=np.abs(delta_m), signedD=delta_d, signedM=delta_m,
                antipodal=np.abs(delta_m)==12, w=w, strata=strata, psu=psu)


def validate_frame(df, contract, refs):
    require(list(df.columns) == contract['columns'] and len(df) == contract['rows'], 'Schema/row-count mismatch')
    a = rebuild(df)
    main = a['main']
    ds, adult, pv = a['design'], a['adult'], a['phq_valid']
    A, B, C = a['Y'] >= 10, a['M'] >= 1, a['D'] >= 1
    signed_mask = main & ~a['antipodal']
    def same_flag(name, expected):
        require(pd.api.types.is_bool_dtype(df[name]), f'Non-boolean flag: {name}')
        require(np.array_equal(df[name].to_numpy(),expected), f'Flag mismatch: {name}')
    same_flag('mec_weight_positive',ds)
    same_flag('sample_main',main)
    same_flag('sample_sensitivity_employed',a['employed'])
    require(np.array_equal(df.phq9_n_valid.to_numpy()[adult & ds],a['item_count'][adult & ds]), 'PHQ valid-item count mismatch')
    require(np.array_equal(df.midpoint_antipodal.to_numpy()[main],a['antipodal'][main]), 'Antipodal flag mismatch')
    numeric_checks = []
    def close(name, actual, expected):
        av, ev = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        require(av.shape == ev.shape and np.isfinite(av).all() and np.isfinite(ev).all(), f'Invalid numeric check: {name}')
        require(np.allclose(av,ev,rtol=contract['relative_tolerance'],atol=contract['absolute_tolerance']), f'Numeric mismatch: {name}')
        numeric_checks.append({'name':name,'values_checked':int(av.size),'max_abs_difference':float(np.max(np.abs(av-ev),initial=0))})
    for col,key,mask in [('phq9','Y',adult&ds&pv),('phq_no_sleep8','Y8',main),('duration_diff_clock_h','signedD',main),('midpoint_diff_abs_h','M',main),('midpoint_diff_signed_h','signedM',signed_mask)]:
        close(col,df[col].to_numpy()[mask],a[key][mask])
    counts = dict(full=len(df),adult=adult.sum(),design=ds.sum(),adult_design=(adult&ds).sum(),phq_valid_adult_design=(adult&ds&pv).sum(),main=main.sum(),employed_main=a['employed'].sum(),signed_midpoint_main=signed_mask.sum(),A=(main&A).sum(),B=(main&B).sum(),C=(main&C).sum(),AB=(main&A&B).sum(),AC=(main&A&C).sum(),none=(main&~B&~C).sum(),M_only=(main&B&~C).sum(),D_only=(main&~B&C).sum(),both=(main&B&C).sum())
    counts = {k:int(v) for k,v in counts.items()}
    require(counts == contract['counts'], 'Cohort/event/group count mismatch')
    idhash=sha(('\n'.join(map(str,sorted(a['ids'][main].astype(np.int64))))+'\n').encode())
    require(idhash==contract['main_id_sha256'], 'Main cohort identity mismatch')
    coverage={}
    for name,mask in [('full_design',ds),('main',main),('none',main&~B&~C),('M_only',main&B&~C),('D_only',main&~B&C),('both',main&B&C)]:
        pairs = pd.DataFrame({'stratum':a['strata'][mask],'psu':a['psu'][mask]}).drop_duplicates()
        per=pairs.groupby('stratum').size()
        require(len(per)==contract['strata'] and len(pairs)==contract['stratum_psu'] and (per==contract['psu_per_stratum']).all(),f'Survey coverage mismatch: {name}')
        coverage[name]={'strata':int(len(per)),'stratum_psu':int(len(pairs)),'design_df':int(len(pairs)-len(per))}
    thresholds={}
    for key,original in [('M',df.midpoint_diff_abs_h.to_numpy()),('D',np.abs(df.duration_diff_clock_h.to_numpy()))]:
        x=a[key][main]; old=original[main]
        tests={'ge_0.5':(x>=.5,old>=.5),'ge_1':(x>=1,old>=1),'gt_1':(x>1,old>1),'ge_2':(x>=2,old>=2)}
        thresholds[key]={}
        for k,(new,prev) in tests.items():
            require(np.array_equal(new,prev),f'Threshold member mismatch: {key} {k}')
            thresholds[key][k]=int(new.sum())
    require(thresholds==contract['threshold_counts'],'Threshold count mismatch')
    mapped={'Y_PHQ9':'Y','D_duration_abs_h':'D','M_midpoint_abs_h':'M','Y8_without_sleep_item':'Y8'}
    def stats(x,w):
        mu=np.average(x,weights=w); var=np.average((x-mu)**2,weights=w)
        return mu,var,np.sqrt(var)
    for row in refs['ALL_VARIABLE_MOMENTS.csv'].itertuples(index=False):
        x=a[mapped[row.variable]][main]; w=a['w'][main] if row.perspective=='weighted_descriptive' else np.ones(len(x)); mu,var,sd=stats(x,w)
        expected=[row.n,row.mean,row.variance_n,row.sd_n,row.denominator]
        actual=[len(x),mu,var,sd,w.sum()]
        if row.perspective=='raw':
            expected.append(row.sample_variance_n_minus_1); actual.append(np.var(x,ddof=1))
        close(f'moment/{row.variable}/{row.perspective}',actual,expected)
    for row in refs['CORRELATIONS_AND_COVARIANCES.csv'].itertuples(index=False):
        yk,xk=row.pair.split('-'); mask=signed_mask if xk=='signedM' else main
        x,y=a[xk][mask],a[yk][mask]; w=a['w'][mask] if row.perspective=='weighted_descriptive' else np.ones(len(x))
        mx,vx,_=stats(x,w); my,vy,_=stats(y,w); cov=np.average((x-mx)*(y-my),weights=w); r=cov/np.sqrt(vx*vy)
        close(f'covariance/{row.pair}/{row.perspective}',[len(x),cov,r,cov,mx,my],[row.n,row.covariance,row.correlation_descriptive,row.crossproduct_identity,row.mean_predictor,row.mean_response])
    flow=refs['sample_flow.json']; close('phase2 weight sum',[a['w'][main].sum()],[flow['weight_sum']])
    return dict(status='PASS',counts=counts,main_id_sha256=idhash,coverage=coverage,thresholds=thresholds,numeric_checks=numeric_checks,numeric_values_checked=sum(c['values_checked'] for c in numeric_checks),inference_executed=False)


def run(input_path,output_path,raw_root=None):
    try:
        contract,refs=load_contract()
        df,hashes=load_data(input_path,contract)
        result=validate_frame(df,contract,refs)
        result['input']=hashes
        result['raw_files_checked']=0
        if raw_root is not None:
            for name,digest in contract['raw_sha256'].items():
                require(sha((Path(raw_root)/Path(name).name).read_bytes())==digest,f'Raw XPT mismatch: {Path(name).name}')
                result['raw_files_checked']+=1
        result['environment']={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__}
    except (ValueError,OSError,KeyError,TypeError,EOFError) as exc:
        result={'status':'FAIL','error':str(exc),'inference_executed':False}
    out=Path(output_path); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--raw-dir',type=Path)
    args=p.parse_args()
    result=run(args.input,args.output,args.raw_dir)
    print(result['status'],result.get('error','Input contract validated; no inference executed.'))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':
    sys.exit(main())
