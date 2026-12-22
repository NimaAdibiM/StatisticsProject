"""Finite-population experiment and independent, paired-PSU rescaled replicates."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from .common import CFG, require, save, table, sha
from .survey import t_ci, weights_ok, TARGETS

B = CFG['replicates']
CORE = TARGETS[:4]


def srs_values(y,a,b,c):
    def contrast(g):
        if not (g.any() and (~g).any()):
            return np.nan
        return y[g].mean()-y[~g].mean()
    return y.mean(),a.mean(),contrast(b),contrast(c)


def simulate(d,out):
    x = [d.loc[d.main,k].to_numpy() for k in ('Y','A','B','C')]
    N = len(x[0])
    truth = srs_values(*x)
    seeds = np.random.SeedSequence(CFG['srs_seed']).spawn(4)
    detail,rows = [],[]
    for n,seed in zip(CFG['srs_sizes'],seeds,strict=True):
        rng = np.random.default_rng(seed)
        values = np.empty((B,4))
        for i in range(B):
            sample = rng.choice(N,size=n,replace=False)
            values[i] = srs_values(*(z[sample] for z in x))
        detail.append(pd.DataFrame(values,columns=CORE).assign(n=n,draw=np.arange(1,B+1)))
        for j,k in enumerate(CORE):
            z = values[:,j]
            valid = np.isfinite(z)
            empirical = z[valid].std(ddof=1)
            theory = np.sqrt((1-n/N)*x[j].var(ddof=1)/n) if j<2 else np.nan
            error = abs(empirical/theory-1)
            rows.append(dict(n=n,stream=seed.spawn_key[0],parameter=k,finite_population=truth[j],
                             center=z[valid].mean(),bias=z[valid].mean()-truth[j],se=empirical,
                             theory=theory,relative_error=error,valid=valid.sum(),invalid=(~valid).sum(),
                             reason='empty subgroup' if not valid.all() else 'none'))
    pd.concat(detail).to_csv(out/'srs_draws.csv',index=False)
    result = table(out,'srs',rows)
    require(result.relative_error.count()==8 and result.relative_error.max()<CFG['srs_max_relative_error'],
            'SRS Monte Carlo discrepancy')


def draw_psus(design):
    rng = np.random.default_rng(CFG['rao_wu_seed'])
    return rng.integers(0,2,size=(B,len(design.h)),dtype=np.int8)


def multiplier(bit,index):
    return 2.0*(bit[index//2]==index%2)


def data_arrays(d):
    return tuple(d.loc[d.main,k].to_numpy(float) for k in ('Y','A','M','D','B','C'))


def point(arr,w):
    weights_ok(w)
    y,a,m,d,b,c = arr
    p = w/w.sum()
    mu,prevalence = p@y,p@a
    sy = np.sqrt(p@((y-mu)**2))
    require(sy>0 and np.ptp(y[w>0])>0,'Zero response variance')
    def rho(x):
        z = x-p@x
        require(np.ptp(x[w>0])>0,'Zero predictor variance')
        return (p@((y-mu)*z))/(sy*np.sqrt(p@(z*z)))
    def diff(g,x):
        pos,neg = p*g,p*(1-g)
        require(min(pos.sum(),neg.sum())>0,'Empty group')
        return pos@x/pos.sum()-neg@x/neg.sum()
    rm,rd = rho(m),rho(d)
    dm,dd = diff(b,y),diff(c,y)
    return dict(zip(TARGETS,(mu,prevalence,dm,dd,rm,rd,rm-rd,rm**2-rd**2,
                             dm/sy,dd/sy,100*diff(b,a),100*diff(c,a),sy),strict=True))


def interval(values,theta,df):
    z = np.asarray(values,float)
    ok = np.isfinite(z)
    invalid = int((~ok).sum())
    result = dict(valid=int(ok.sum()),invalid=invalid,escalate=invalid>len(z)*.01)
    if invalid or ok.sum()<2 or np.ptp(z)==0:
        return dict(**result,status='WITHHELD')
    se = z.std(ddof=1)
    lo,hi = t_ci(theta,se,df)
    left,right = np.quantile(z,[.025,.975])
    return dict(**result,status='CALCULATED',mean=z.mean(),boot_se=se,
                t_lo=lo,t_hi=hi,pct_lo=left,pct_hi=right)


def init_fit(model,weights,index,arr):
    global CONTEXT
    CONTEXT = model,weights,index,arr


def refit(task):
    i,bits = task
    model,w,index,arr = CONTEXT
    rw = w*multiplier(bits,index)
    try:
        updated,diagnostics,_ = model.solve(rw)
        return dict(draw=i,error='',**point(arr,updated),**diagnostics)
    except (ValueError,FloatingPointError,ConvergenceWarning) as exc:
        return dict(draw=i,error=str(exc).splitlines()[0])


def bootstrap(d,design,main,model,w2,diag,out,workers,log):
    bits = draw_psus(design)
    cols = ['h'+str(int(h)) for h in design.h]
    choices = pd.DataFrame(bits,columns=cols)
    choices.insert(0,'draw',np.arange(1,B+1))
    choices.to_csv(out/'psu_draws.csv',index=False)
    table(out,'psu_key',[dict(column=col,zero=design.pairs[2*i,1],one=design.pairs[2*i+1,1],
                            one_selected=bits[:,i].sum()) for i,col in enumerate(cols)])
    arr = data_arrays(d)
    m = d.main.to_numpy()
    df = design.coverage(m)['df']
    records = []
    for i,bit in enumerate(bits,1):
        rw = design.w*multiplier(bit,design.index)
        try:
            records.append(dict(draw=i,error='',**point(arr,rw[m])))
        except (ValueError,FloatingPointError) as exc:
            records.append(dict(draw=i,error=str(exc)))
    result = table(out,'mec_draws',records)
    comparison = []
    for k in TARGETS:
        ref = main.loc[k]
        row = interval(result[k],ref.estimate,df)
        comparison.append(dict(parameter=k,estimate=ref.estimate,se=ref.se,method=ref.method,
                               lo=ref.lo,hi=ref.hi,df=df,**row,
                               relative_change=row.get('boot_se',np.nan)/ref.se-1))
    comp = table(out,'bootstrap',comparison)
    result[list(TARGETS)].cov().to_csv(out/'bootstrap_covariance.csv',index_label='parameter')
    log('Rao-Wu MEC finished. Starting 5000 paired refits, workers='+str(workers))
    args = (model,design.w[d.adult],design.index[d.adult],arr)
    fits = []
    with ProcessPoolExecutor(max_workers=workers,initializer=init_fit,initargs=args) as pool:
        for record in pool.map(refit,enumerate(bits,1),chunksize=20):
            fits.append(record)
            if len(fits)%500==0:
                table(out,'ipw_draws',fits)
                log(f"Refits {len(fits)}/{B}")
    z = pd.DataFrame(fits)
    ipw = point(arr,w2)
    rows = []
    for k in TARGETS:
        row = interval(z[k],ipw[k],df)
        rows.append(dict(parameter=k,mec=main.loc[k,'estimate'],estimate=ipw[k],df=df,**row,
                         interpretation='diagnostic only: lost employment category' if diag['lost_categories']
                         else diag['status']))
    table(out,'ipw_sensitivity',rows)
    save(out/'bootstrap_checks.json',dict(seed=CFG['rao_wu_seed'],draws=len(bits),
         unique_patterns=len(np.unique(bits,axis=0)),selection_sha256=sha(out/'psu_draws.csv'),
         official_failures=int(result.error.ne('').sum()),refit_failures=int(z.error.ne('').sum()),
         refit_success=int(z.error.eq('').sum()),refit_support=diag['status'],
         fit_extremes={k:[z[k].min(),z[k].max()] for k in
                       ['p1_min','p1_max','p2_min','p2_max','max_factor','retention','iter1','iter2']},
         min_p_alerts=int((z[['p1_min','p2_min']].min(axis=1)<.05).sum()),
         factor_alerts=int((z.max_factor>10).sum()),ess_alerts=int((z.retention<.7).sum())))
    require((comp.status=='CALCULATED').all() and (z.error=='').all(),'Review invalid replicates')
