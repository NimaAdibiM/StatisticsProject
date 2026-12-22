"""Linearized statistics. Each Estimate carries its own joint influence column."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from .common import require, table, ess

GROUPS = ('G00','G10','G01','G11')
TARGETS = ('mu','pA','dM','dD','rM','rD','dr','dR2','stdM','stdD','ppM','ppD','sd')


@dataclass
class Estimate:
    value: float
    u: np.ndarray

    def __sub__(self, other):
        return Estimate(self.value-other.value, self.u-other.u)

    def ratio(self, other):
        r = self.value/other.value
        return Estimate(r, (self.u-r*other.u)/other.value)

    def square(self):
        return Estimate(self.value**2, 2*self.value*self.u)


def weights_ok(w):
    require(np.isfinite(w).all() and (w >= 0).all() and w.sum()>0, 'Invalid or empty weight')


def mean(x,w,domain):
    m = np.asarray(domain, bool)
    z = np.asarray(x, float)[m]
    weights_ok(w[m])
    require(np.isfinite(z).all(), 'Missing value inside domain')
    p = w[m]/w[m].sum()
    est = p @ z
    u = np.zeros(len(m))
    u[m] = p*(z-est)
    return Estimate(est,u)


def spread(x,w,m):
    mu = mean(x,w,m).value
    var = mean((x-mu)**2,w,m)
    require(var.value>0 and np.ptp(np.asarray(x)[m & (w>0)])>0,'Zero variance')
    sd = np.sqrt(var.value)
    return Estimate(sd,var.u/(2*sd))


def corr(x,y,w,m):
    sx, sy = spread(x,w,m),spread(y,w,m)
    z = mean((x-mean(x,w,m).value)*(y-mean(y,w,m).value),w,m)
    return z.ratio(sx).ratio(sy)


class Design:
    def __init__(self, h, j, w):
        w = np.asarray(w, float)
        require(np.isfinite(w).all() and np.all(w>0) and len(w)>0,'Nonpositive design weight')
        ids = np.column_stack([h,j])
        require(np.isfinite(ids).all() and len(ids)==len(w),'Invalid design ID')
        self.pairs,self.index = np.unique(ids,axis=0,return_inverse=True)
        self.h,counts = np.unique(self.pairs[:,0],return_counts=True)
        require(np.all(counts==2),'Exactly two variance units per stratum required')
        self.w = np.asarray(w,float)

    def coverage(self, m):
        active = np.unique(self.index[m])
        h = len(np.unique(self.pairs[active,0]))
        return dict(n=int(np.sum(m)),psus=len(active),strata=h,df=len(active)-h,
                    mass=self.w[m].sum(),kish=ess(self.w[m]))

    def covariance(self, u):
        u = np.asarray(u).reshape(len(self.index),-1)
        totals = np.zeros((len(self.pairs),u.shape[1]))
        np.add.at(totals, self.index, u)
        by_h = totals.reshape(len(self.h),2,-1)
        centered = (by_h-by_h.mean(axis=1,keepdims=True)).reshape(totals.shape)
        return 2*centered.T@centered


def kg(p,v,n,df,events):
    require(0<p<1 and np.isfinite(v) and v>0 and n>1 and df>0,'KG undefined at boundary/zero variance or invalid df')
    deff = v*n/(p*(1-p))
    ne = min(n,n/deff)
    adj = min(n,n/deff*(stats.t.ppf(.975,n-1)/stats.t.ppf(.975,df))**2)
    a,b = p*adj,(1-p)*adj
    lo,hi = stats.beta.ppf(.025,a,b+1),stats.beta.ppf(.975,a+1,b)
    width = hi-lo
    suppress = ne<30 or n<30 or width>=.30 or (width>.05 and width/p>1.3)
    status = 'SUPPRESS' if suppress else ('REVIEW' if events==0 or df<8 else 'PRESENT')
    return dict(lo=lo,hi=hi,deff=deff,n_eff=ne,n_eff_df=adj,width=width,
                relative_width_pct=100*width/p,events=events,nchs=status)


def t_ci(value,se,df):
    require(df>0 and np.isfinite(se) and se>0,'No valid t interval')
    d = stats.t.ppf(.975,df)*se
    return value-d,value+d


def holm(p):
    p = np.asarray(p)
    require(np.isfinite(p).all() and np.all((p>=0)&(p<=1)),'Bad p')
    i = p.argsort()
    a = np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(p),0,-1)))
    return a[i.argsort()]


def wald(mu,V,df):
    C = np.eye(4)[1:] - np.eye(4)[0]
    z = C@mu
    W = C@V@C.T
    require(df>0 and np.linalg.matrix_rank(W)==3 and np.min(np.linalg.eigvalsh(W))>0,'Singular contrast')
    f = z @ np.linalg.solve(W,z)/3
    return f,stats.f.sf(f,3,df)


def estimates(d, design, m, outcome='Y', threshold='ge1', full=True):
    w = design.w
    y = d[outcome].to_numpy()
    a = d.A.to_numpy()
    values = {'mu':mean(y,w,m),'sd':spread(y,w,m)}
    masks = {}
    if outcome=='Y':
        values['pA'] = mean(a,w,m)
    for k in ('M','D'):
        x = d[k].to_numpy()
        flag = {'ge1':x>=1,'ge0.5':x>=.5,'gt1':x>1,'ge2':x>=2}[threshold]
        for j in ('0','1'):
            part = m & (flag==int(j))
            values['mu'+k+j] = mean(y,w,part)
            masks['mu'+k+j] = part
            if outcome=='Y':
                values['p'+k+j] = mean(a,w,part)
                masks['p'+k+j] = part
        diff = values['mu'+k+'1']-values['mu'+k+'0']
        values['d'+k] = diff
        values['std'+k] = diff.ratio(values['sd'])
        if outcome=='Y':
            gap = values['p'+k+'1']-values['p'+k+'0']
            values['pp'+k] = Estimate(100*gap.value,100*gap.u)
        if full:
            values['r'+k] = corr(x,y,w,m)
    if full:
        values['dr'] = values['rM']-values['rD']
        values['dR2'] = values['rM'].square()-values['rD'].square()
        for i,k in enumerate(GROUPS):
            masks[k] = m & (d.group.to_numpy()==i)
            values[k] = mean(y,w,masks[k])
    return values,masks


def summarize(design,d,m,values,masks,case):
    V = design.covariance(np.column_stack([t.u for t in values.values()]))
    V = pd.DataFrame(V,index=list(values),columns=list(values))
    rows = []
    for k,t in values.items():
        use = masks.get(k,m)
        info = design.coverage(use)
        se = np.sqrt(V.loc[k,k])
        if k.startswith('p') and not k.startswith('pp'):
            ci = kg(t.value,se**2,info['n'],info['df'],int(d.A[use].sum()))
            method = 'KG'
        else:
            lo,hi = t_ci(t.value,se,info['df'])
            ci,method = dict(lo=lo,hi=hi),'Taylor-delta t'
        unit = ('proportion' if method=='KG' else 'percentage points' if k.startswith('pp')
                else 'unitless' if k.startswith(('r','dr','dR','std')) else 'score points')
        rows.append(dict(case=case,parameter=k,unit=unit,estimate=t.value,se=se,**info,method=method,**ci))
    return pd.DataFrame(rows),V


def inference(d, design, out):
    m = d.main.to_numpy()
    values,masks = estimates(d, design, m)
    main,V = summarize(design,d,m,values,masks,'MEC')
    main.to_csv(out/'estimates.csv',index=False)
    V.to_csv(out/'joint_covariance.csv',index_label='parameter')
    V.loc[list(GROUPS),list(GROUPS)].to_csv(out/'group_covariance.csv',index_label='group')
    df = design.coverage(m)['df']
    main = main.set_index('parameter')
    unweighted = Design(d.strata,d.psu,np.ones(len(d)))
    raw,_ = estimates(d,unweighted,m)
    table(out,'unweighted_descriptive',[dict(parameter=k,estimate=t.value,n=masks.get(k,m).sum())
                                      for k,t in raw.items()])
    tests = []
    for k in ['M','D']:
        r = main.loc['d'+k]
        t = r.estimate/r.se
        tests.append(dict(parameter='d'+k,null=0,alternative='two-sided',alpha=.05,df=df,
                          estimate=r.estimate,se=r.se,lo=r.lo,hi=r.hi,t=t,p=2*stats.t.sf(abs(t),df),
                          cov10=V.loc['mu'+k+'1','mu'+k+'0']))
    adjust(tests)
    table(out,'tests',tests)
    four_groups(d,main,V,df,out)
    return main


def adjust(rows):
    for row,p in zip(rows,holm([t['p'] for t in rows])):
        row.update(holm=p,reject=p<.05)


def four_groups(d,main,V,df,out):
    groups = list(GROUPS)
    y = [d.Y[d.main & (d.group==i)].to_numpy() for i in range(4)]
    table(out,'groups',[dict(group=k,raw_mean=x.mean(),raw_var=x.var(ddof=1),
                             raw_median=np.median(x),skew=stats.skew(x),**main.loc[k].to_dict())
                        for k,x in zip(groups,y)])
    f,p = wald(main.loc[groups,'estimate'].to_numpy(),V.loc[groups,groups].to_numpy(),df)
    rows = [dict(test='survey_Wald',role='primary',F=f,df1=3,df2=df,p=p,Q=3*f)]
    n = np.array([len(x) for x in y])
    precision = n/np.array([x.var(ddof=1) for x in y])
    welch_df = 15/(3*np.sum((1-precision/precision.sum())**2/(n-1)))
    for k,(stat,pval),df2 in [
        ('classical',stats.f_oneway(*y),sum(n)-4),
        ('Welch',stats.f_oneway(*y,equal_var=False),welch_df),
        ('Brown_Forsythe',stats.levene(*y,center='median'),sum(n)-4)]:
        rows.append(dict(test=k,role='educational',F=stat,df1=3,df2=df2,p=pval))
    table(out,'omnibus',rows)
    if p<.05:
        pairs = []
        for j,i in combinations(groups,2):
            gap = main.loc[i,'estimate']-main.loc[j,'estimate']
            se = np.sqrt(V.loc[i,i]+V.loc[j,j]-2*V.loc[i,j])
            lo,hi = t_ci(gap,se,df)
            pairs.append(dict(contrast=i+'-'+j,estimate=gap,se=se,lo=lo,hi=hi,df=df,
                              t=gap/se,p=2*stats.t.sf(abs(gap/se),df)))
        adjust(pairs)
        table(out,'pairwise',pairs)


def sensitivities(d,design,out):
    m = d.main.to_numpy()
    summary = []
    for label,mask,outcome in [('Y8',m,'Y8'),('employed',d.employed.to_numpy(),'Y')]:
        v,q = estimates(d,design,mask,outcome)
        summary.append(summarize(design,d,mask,v,q,label)[0])
    for cut in ('ge0.5','ge1','gt1','ge2'):
        v,q = estimates(d,design,m,threshold=cut,full=False)
        summary.append(summarize(design,d,m,v,q,cut)[0])
    for k in ('signedM','signedD'):
        use = m & ~d.antipodal.to_numpy() if k=='signedM' else m
        r = {'r_'+y:corr(d[k].to_numpy(),d[y].to_numpy(),design.w,use) for y in ('Y','Y8')}
        summary.append(summarize(design,d,use,r,{},k)[0])
    ph = d.phq.to_numpy()
    v = {k:mean(d[y],design.w,ph) for k,y in [('mu','Y'),('pA','A')]}
    summary.append(summarize(design,d,ph,v,{},'PHQ_only')[0])
    pd.concat(summary).to_csv(out/'sensitivity.csv',index=False)
    a = d[d.adult]
    table(out,'fixed_sample_bounds',[dict(parameter=k,n=len(a),observed=a[y].count(),
          lower=np.average(a[y].fillna(0),weights=a.w),upper=np.average(a[y].fillna(top),weights=a.w),
          interval='hypothetical fixed-sample bound, not a CI') for k,y,top in [('mu','Y',27),('pA','A',1)]])
