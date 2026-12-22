"""Numerical audit independent of phase3 imports. Rebuild from original XPT.
For a stratum with two sampled PSUs the WR contribution is the outer product
of their difference. Get that difference as the derivative in the direction
(+w in PSU1, -w in PSU2), using a complex step on the entire statistic.
"""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats, special

GROUPS = ['G00','G10','G01','G11']


def rebuild_raw(raw,master):
    def read(name):
        x = pd.read_sas(raw/(name+'_L.xpt'),format='xport',encoding='ascii')
        return x.replace(5.397605346934028e-79,0).set_index('SEQN',verify_integrity=True)
    x = read('DEMO')
    for f in ('SLQ','DPQ','OCQ','BMX'):
        x = x.join(read(f),validate='1:1')
    x = x[x.WTMEC2YR>0].copy()
    assert len(x)==8860
    q = x[[f'DPQ0{i}0' for i in range(1,10)]]
    x['Y'] = q.where(q.isin(range(4))).sum(axis=1,min_count=9)
    x['Y8'] = x.Y-x.DPQ030
    def times(s,e):
        def minute(z):
            t = pd.to_datetime(x[z],format='%H:%M',errors='coerce')
            return 60*t.dt.hour+t.dt.minute
        start = minute(s)
        length = (minute(e)-start)%1440
        length = length.mask(length==0)
        return length,(start+length/2)%1440
    t1,u1 = times('SLQ300','SLQ310')
    t2,u2 = times('SLQ320','SLQ330')
    x['signedD'] = (t2-t1)/60
    x['signedM'] = ((u2-u1+720)%1440-720)/60
    x['D'],x['M'] = abs(x.signedD),abs(x.signedM)
    x['w'] = x.WTMEC2YR
    x['A'] = (x.Y>=10).astype(float)
    ready = pd.read_csv(master,low_memory=False).set_index('SEQN')
    assert set(ready.index[ready.WTMEC2YR>0])==set(x.index)
    x = x.loc[ready.index[ready.WTMEC2YR>0]]
    keys = ['WTMEC2YR','SDMVSTRA','SDMVPSU','RIDAGEYR','RIAGENDR','DMDHHSIZ','DMDBORN4','OCD150','RIDRETH3']
    np.testing.assert_allclose(x[keys],ready.loc[x.index,keys],atol=1e-8,rtol=1e-12)
    a = x[x.RIDAGEYR>=18].copy()
    ph = a.dropna(subset=['Y'])
    main = ph.dropna(subset=['M','D'])
    assert [len(a),len(ph),len(main)]==[6337,5455,5340]
    assert set(main.index)==set(ready.index[ready.sample_main])
    np.testing.assert_allclose(ph.Y,ready.loc[ph.index,'phq9'])
    np.testing.assert_allclose(main[['Y8','signedD','M']],ready.loc[main.index,
                               ['phq_no_sleep8','duration_diff_clock_h','midpoint_diff_abs_h']],atol=1e-12)
    return x,a,ph,main


def reference(z,w,case='MEC'):
    def avg(v,idx=slice(None)):
        return np.sum(w[idx]*v[idx])/np.sum(w[idx])
    y = z['Y8' if case=='Y8' else 'Y'].to_numpy()
    a = z.A.to_numpy()
    def pearson(u,v):
        cov = avg(u*v)-avg(u)*avg(v)
        return cov/np.sqrt((avg(u*u)-avg(u)**2)*(avg(v*v)-avg(v)**2))
    if case.startswith('signed'):
        return {'r_'+k:pearson(z[case].to_numpy(),z[k].to_numpy()) for k in ('Y','Y8')}
    r = dict(mu=avg(y),pA=avg(a))
    if case=='PHQ_only':
        return r
    r['sd'] = np.sqrt(avg(y*y)-avg(y)**2)
    if case=='Y8':
        del r['pA']
    flags = []
    for k in ('D','M'):
        v = z[k].to_numpy()
        g = v>1 if case=='gt1' else v>={'ge2':2,'ge0.5':.5}.get(case,1)
        flags.append(g)
        r['mu'+k+'1'],r['mu'+k+'0'] = avg(y,g),avg(y,~g)
        r['d'+k] = avg(y,g)-avg(y,~g)
        r['std'+k] = r['d'+k]/r['sd']
        if case!='Y8':
            r['p'+k+'1'],r['p'+k+'0'] = avg(a,g),avg(a,~g)
            r['pp'+k] = 100*(avg(a,g)-avg(a,~g))
        r['r'+k] = pearson(y,v)
    r['dr'] = r['rM']-r['rD']
    r['dR2'] = r['rM']**2-r['rD']**2
    for g in GROUPS:
        r[g] = avg(y,(flags[0]==int(g[2])) & (flags[1]==int(g[1])))
    return r


def kg_f(p,se,n,df):
    size = min(n,p*(1-p)/se**2*(stats.t.isf(.025,n-1)/stats.t.isf(.025,df))**2)
    a,b = size*p,size-size*p
    def endpoint(u,v,q):
        return 1/(1+v/(u*stats.f.ppf(q,2*u,2*v)))
    return endpoint(a,b+1,.025),endpoint(a+1,b,.975)


def classical(samples,unequal=False):
    sizes = np.array(list(map(len,samples)))
    x = np.array([s.mean() for s in samples])
    ss = np.array([sum((s-s.mean())**2) for s in samples])
    if unequal:
        wt = sizes*(sizes-1)/ss
        v = sum((1-wt/sum(wt))**2/(sizes-1))
        stat = sum(wt*(x-np.average(x,weights=wt))**2)/(3*(1+4*v/15))
        df = 5/v
    else:
        df = sum(sizes)-4
        stat = sum(sizes*(x-np.mean(np.concatenate(samples)))**2)/3/(sum(ss)/df)
    return stat,df


def ridge_predict(x,y,w):
    # Newton solution of the penalized score. Intercept is the first column.
    w = w*np.count_nonzero(w)/sum(w)
    penalty = np.diag([0]+[.1]*(x.shape[1]-1))
    coef = np.zeros(x.shape[1])
    for _ in range(80):
        p = special.expit(x@coef)
        score = x.T@(w*(y-p))-penalty@coef
        hessian = x.T@((w*p*(1-p))[:,None]*x)+penalty
        delta = np.linalg.solve(hessian,score)
        coef += delta
        if np.max(abs(delta))<1e-10:
            return special.expit(x@coef)
    raise ArithmeticError('Newton did not converge')


def audit(out,raw,master,spec):
    details = []
    def fetch(k):
        return pd.read_csv(out/(k+'.csv'),float_precision='round_trip')
    def check(label,actual,expected,atol=None):
        a,b = np.asarray(actual,float),np.asarray(expected,float)
        tol = spec['atol'] if atol is None else atol
        relative = spec['rtol'] if atol is None else 0
        ok = a.shape==b.shape and np.isfinite(a).all() and np.allclose(a,b,atol=tol,rtol=relative)
        details.append(dict(check=label,count=a.size,max_abs_error=np.max(abs(a-b)),
                     atol=tol,rtol=relative,status='PASS' if ok else 'FAIL',
                     actual=float(a) if a.ndim==0 else None,expected=float(b) if b.ndim==0 else None))
        if not ok:
            pd.DataFrame(details).to_csv(out/'independent.csv',index=False)
            raise AssertionError((label,details[-1]))
    x,a,ph,main = rebuild_raw(raw,master)
    check('raw XPT design, adults, PHQ, analytic counts',list(map(len,[x,a,ph,main])),[8860,6337,5455,5340])
    strata = x.groupby('SDMVSTRA')['SDMVPSU'].unique()
    assert len(strata)==15 and all(len(c)==2 for c in strata)
    computed = fetch('estimates')
    sensitivity = fetch('sensitivity')
    cases = dict(MEC=main,Y8=main,employed=main[main.OCD150.isin([1,2])],
                 signedM=main[main.M!=12],signedD=main,PHQ_only=ph)
    cases.update({k:main for k in ['ge0.5','ge1','gt1','ge2']})
    for case,z in cases.items():
        tab = computed if case=='MEC' else sensitivity[sensitivity.case==case]
        w = z.w.to_numpy()
        point = reference(z,w,case)
        names = list(tab.parameter)
        assert names and set(names)<=point.keys()
        increments = []
        for h,psus in strata.items():
            first,second = sorted(psus)
            direction = np.where(z.SDMVSTRA==h,np.where(z.SDMVPSU==first,1,-1),0)
            imaginary = reference(z,w*(1+1e-18j*direction),case)
            increments.append([imaginary[k].imag/1e-18 for k in names])
        V = pd.DataFrame(np.einsum('hi,hj->ij',increments,increments),columns=names,index=names)
        for t in tab.itertuples():
            key = t.parameter
            g = z
            if key.startswith(('muM','muD','pM','pD')):
                u = z[key[-2]]
                pos = u>1 if case=='gt1' else u>={'ge0.5':.5,'ge2':2}.get(case,1)
                g = z[pos==int(key[-1])]
            if key in GROUPS:
                g = z[((z.M>=1)==int(key[1]))&((z.D>=1)==int(key[2]))]
            df = g.groupby('SDMVSTRA').SDMVPSU.nunique().sub(1).sum()
            value,se = point[key],np.sqrt(V.at[key,key])
            label = case+'/'+key+'/'
            check(label+'count_df',[t.n,t.df],[len(g),df])
            check(label+'point',t.estimate,value)
            check(label+'SE',t.se,se)
            if key in ['pA','pM1','pM0','pD1','pD0']:
                limits = kg_f(value,se,len(g),df)
                assert t.nchs=='PRESENT' and 0<t.lo<value<t.hi<1
                check(label+'events',t.events,g.A.sum())
            else:
                limits = stats.t.interval(.95,df,loc=value,scale=se)
            check(label+'CI',[t.lo,t.hi],limits)
        if case=='MEC':
            check('full joint covariance',fetch('joint_covariance').set_index('parameter').loc[names,names],V)
            cov,mu = V,point
    rawvals = reference(main,np.ones(len(main)))
    for row in fetch('unweighted_descriptive').itertuples():
        check('raw/'+row.parameter,row.estimate,rawvals[row.parameter])
    for k in ['mu','pA']:
        high = 27 if k=='mu' else 1
        total = reference(ph,ph.w.to_numpy(),'PHQ_only')[k]*ph.w.sum()
        bounds = fetch('fixed_sample_bounds').set_index('parameter').loc[k]
        check('bounds/'+k,[bounds.lower,bounds.upper],[total/a.w.sum(),(total+high*(a.w.sum()-ph.w.sum()))/a.w.sum()])
    # A different basis of adjacent group differences.
    C = np.diff(np.eye(4),axis=0)
    u = C@np.array([mu[k] for k in GROUPS])
    F = u@np.linalg.inv(C@cov.loc[GROUPS,GROUPS].values@C.T)@u/3
    samples = [main.Y[((main.M>=1)==int(k[1]))&((main.D>=1)==int(k[2]))].to_numpy() for k in GROUPS]
    tests = {'survey_Wald':(F,15),'Welch':classical(samples,True),'classical':classical(samples),
             'Brown_Forsythe':classical([abs(s-np.median(s)) for s in samples])}
    for t in fetch('omnibus').itertuples():
        f,df = tests[t.test]
        check(t.test+'/F_df',[t.F,t.df1,t.df2],[f,3,df])
        check(t.test+'/log_p',np.log(t.p),stats.f.logsf(f,3,df))
    assert (out/'pairwise.csv').exists()==bool(stats.f.sf(F,3,15)<.05)
    families = [('tests',[('muM1','muM0'),('muD1','muD0')])]
    if (out/'pairwise.csv').exists():
        families += [('pairwise',[(i,j) for j,i in combinations(GROUPS,2)])]
    for name,pairs in families:
        tab = fetch(name)
        assert len(tab)==len(pairs)
        ps = []
        for t,(i,j) in zip(tab.itertuples(),pairs):
            gap = mu[i]-mu[j]
            err = np.sqrt(sum((1 if l==k else -1)*cov.at[l,k] for l in (i,j) for k in (i,j)))
            ps.append(stats.f.sf((gap/err)**2,1,15))
            check(name+'/'+i+'-'+j,[t.estimate,t.se,t.lo,t.hi,t.t,t.p],
                  [gap,err,*stats.t.interval(.95,15,loc=gap,scale=err),gap/err,ps[-1]])
        # Closed Bonferroni tests yield Holm's adjusted p-value.
        adjusted = [max(min(sub)*r for r in range(1,len(ps)+1) for sub in combinations(ps,r) if p in sub) for p in ps]
        check(name+'/Holm',tab.holm,np.minimum(1,adjusted))
        check(name+'/decisions',tab.reject,np.array(adjusted)<.05)
    validate_simulation(fetch,main,check,spec)
    validate_draws(fetch,a,main,strata,check,spec)
    pd.DataFrame(details).to_csv(out/'independent.csv',index=False)
    return dict(blocks=len(details),numbers=sum(r['count'] for r in details),status='PASS',
                source='5 XPT joined with unique keys; complex-step PSU perturbations, F KG, closed testing, independent Newton',
                r_survey='NOT_RUN')


def validate_simulation(fetch,z,check,spec):
    rows = fetch('srs')
    detail = fetch('srs_draws')
    N = len(z)
    seed = np.random.SeedSequence(spec['srs_seed'])
    y = z.Y.to_numpy()
    for n,stream in zip([30,100,500,1000],seed.spawn(4)):
        rng = np.random.Generator(np.random.PCG64(stream))
        ix = np.stack([rng.choice(N,n,replace=False) for _ in range(5000)])
        assert np.all(np.diff(np.sort(ix,axis=1),axis=1)>0)
        sample = y[ix]
        expected = [sample.sum(axis=1)/n,(sample>=10).sum(axis=1)/n]
        for k in ('M','D'):
            mask = z[k].to_numpy()[ix]>=1
            count = mask.sum(axis=1)
            expected.append((sample*mask).sum(axis=1)/count-(sample*~mask).sum(axis=1)/(n-count))
        keys = ['mu','pA','dM','dD']
        check('SRS/draws/'+str(n),detail.loc[detail.n==n,keys],np.array(expected).T)
        X = rows[rows.n==n].set_index('parameter').loc[keys]
        check('SRS/center/'+str(n),X.center,np.mean(expected,axis=1))
        check('SRS/SE/'+str(n),X.se,np.std(expected,axis=1,ddof=1))
        check('SRS/FPC/'+str(n),X.theory.iloc[:2],
              np.sqrt(np.var([y,y>=10],axis=1)*(N-n)/((N-1)*n)))
        assert (X.valid==5000).all() and X.relative_error.max()<.05


def validate_draws(fetch,a,z,strata,check,spec):
    key = fetch('psu_key')
    draws = fetch('psu_draws')
    regular = fetch('mec_draws')
    fitted = fetch('ipw_draws')
    for t in (regular,fitted,draws):
        assert np.array_equal(t.draw,np.arange(1,5001))
    bits = draws[key.column].to_numpy()
    assert bits.shape==(5000,15) and np.isin(bits,[0,1]).all()
    assert np.array_equal(bits,np.random.default_rng(spec['rao_wu_seed']).integers(2,size=bits.shape,dtype=np.int8))
    # Independently reduce all 5000 replicates to weighted PSU totals.
    y,m,d = z.Y,z.M,z.D
    a0 = y>=10
    totals = pd.DataFrame(dict(one=1,y=y,yy=y*y,m=m,d=d,mm=m*m,dd=d*d,
                               my=m*y,dy=d*y,a=a0.astype(float)),index=z.index)
    for k,g in [('B',m>=1),('C',d>=1)]:
        totals[k],totals[k+'y'],totals[k+'a'] = g.astype(float),g*y,(g&a0).astype(float)
    by_unit = totals.mul(z.w,axis=0).groupby([z.SDMVSTRA,z.SDMVPSU]).sum()
    assert list(key.column)==['h'+str(int(h)) for h in strata.index]
    assert list(by_unit.index)==[(h,j) for h,row in zip(strata.index,key.itertuples()) for j in (row.zero,row.one)]
    mult = 2*np.stack([1-bits,bits],axis=-1).reshape(5000,30)
    assert (mult.sum(axis=1)==30).all()
    r = pd.DataFrame(mult@by_unit.values,columns=totals.columns)
    r = r.div(r.one,axis=0)
    sd = np.sqrt(r.yy-r.y**2)
    rm = (r.my-r.m*r.y)/sd/np.sqrt(r.mm-r.m**2)
    rd = (r.dy-r.d*r.y)/sd/np.sqrt(r.dd-r.d**2)
    expected = dict(mu=r.y,pA=r.a,sd=sd,rM=rm,rD=rd,dr=rm-rd,dR2=rm**2-rd**2)
    for k,g in [('M','B'),('D','C')]:
        for suffix,prefix,factor in [('y','d',1),('a','pp',100)]:
            expected[prefix+k] = factor*(r[g+suffix]-r[g]*r[suffix])/(r[g]*(1-r[g]))
        expected['std'+k] = expected['d'+k]/sd
    for k,e in expected.items():
        check('Rao-Wu/all/'+k,regular[k],e)
    columns = list(expected)
    check('Rao-Wu/cov',fetch('bootstrap_covariance').set_index('parameter').loc[columns,columns],
          np.cov(np.array(list(expected.values()))))
    for label,data in [('bootstrap',regular),('ipw_sensitivity',fitted)]:
        summary = fetch(label)
        assert set(summary.parameter)==set(columns)
        for t in summary.itertuples():
            v = data[t.parameter]
            se = np.sqrt(sum((v-v.mean())**2)/4999)
            check(label+'/'+t.parameter,[t.boot_se,t.t_lo,t.t_hi,t.pct_lo,t.pct_hi],
                  [se,*stats.t.interval(.95,15,loc=t.estimate,scale=se),*v.quantile([.025,.975])])
            assert t.valid==5000 and t.invalid==0
    base = fetch('ipw_sensitivity').set_index('parameter').estimate
    coeff = fetch('response_coefficients')
    age = (a.RIDAGEYR-50)/20
    basic = [np.ones(len(a)),age,age*age,a.RIAGENDR==2,a.OCD150.isin([1,2]),~a.OCD150.between(1,4)]
    X = np.column_stack(basic+[a.DMDHHSIZ-3,a.DMDBORN4==2,~a.DMDBORN4.isin([1,2])]+
                        [a.RIDRETH3==k for k in [2,3,4,6,7]]+[a.M.notna(),a.D.fillna(0),a.M.fillna(0)])
    ok = a.Y.notna().values
    T = np.column_stack(basic+[a.Y*.2])[ok]
    sleep = a.M.notna().values[ok]
    assert np.array_equal(a.index[ok][sleep],z.index)
    for i in [0]+spec['ipw_check_draws']:
        w = a.w.to_numpy().copy()
        if i:
            for j,h in enumerate(strata.index):
                ix = a.SDMVSTRA==h
                psu = sorted(strata[h])[bits[i-1,j]]
                w[ix] *= np.where(a.SDMVPSU[ix]==psu,2,0)
        p = ridge_predict(X,ok,w)
        w1 = w[ok]/p[ok]
        q = ridge_predict(T,sleep,w1)
        if i==0:
            for stage,mat,target in [(1,X,p),(2,T,q)]:
                fitted_p = special.expit(mat@coeff.loc[coeff.stage==stage,'coefficient'].values)
                check('Newton/p'+str(stage),fitted_p,target,spec['ipw_oracle_probability_atol'])
        else:
            record = fitted.iloc[i-1]
            check('Newton/pmin/'+str(i),[record.p1_min,record.p2_min],[min(p[w>0]),min(q[w1>0])],
                  spec['ipw_oracle_probability_atol'])
        ref = reference(z,(w1/q)[sleep])
        actual = fitted.iloc[i-1] if i else base
        check('Newton/effects/'+str(i),actual[columns],[ref[k] for k in columns],spec['ipw_oracle_effect_atol'])
