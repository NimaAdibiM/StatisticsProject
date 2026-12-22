"""Prespecified sequential coverage/response scenario. No outcome contrasts here."""
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from .common import CFG, SPEC, sha, save, table, utc, ess, require

PARAM = CFG['ipw']
WARN = PARAM['warnings']


def fit(x, y, w, max_iter=PARAM['max_iter']):
    require(np.isfinite(w).all() and (w >= 0).all(), 'Bad fit weight')
    keep = w > 0
    require(len(np.unique(y[keep])) == 2, 'Single response class')
    z = w[keep]
    mod = LogisticRegression(C=PARAM['C'], solver=PARAM['solver'], fit_intercept=True,
                             max_iter=max_iter, tol=PARAM['tol'], l1_ratio=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        mod.fit(x[keep], y[keep], sample_weight=z/z.mean())
    p = mod.predict_proba(x)[:,1]
    require(np.isfinite(p[keep]).all() and ((p[keep]>0)&(p[keep]<1)).all(), 'Probability boundary')
    return p, int(mod.n_iter_[0]), np.r_[mod.intercept_,mod.coef_[0]]


@dataclass
class Response:
    x1: np.ndarray
    x2: np.ndarray
    ok: np.ndarray
    sleep: np.ndarray
    names1: list
    names2: list

    def solve(self, w):
        p, it1, b1 = fit(self.x1, self.ok, w)
        w1 = np.divide(w[self.ok], p[self.ok], out=np.zeros(self.ok.sum()), where=w[self.ok]>0)
        q, it2, b2 = fit(self.x2, self.sleep, w1)
        w2 = np.divide(w1[self.sleep], q[self.sleep], out=np.zeros(self.sleep.sum()), where=w1[self.sleep]>0)
        base = w[self.ok][self.sleep]
        factor = w2[base>0]/base[base>0]
        diag = dict(iter1=it1, iter2=it2, p1_min=p[w>0].min(), p1_max=p[w>0].max(),
                    p2_min=q[w1>0].min(), p2_max=q[w1>0].max(), max_factor=factor.max(),
                    ess=ess(w2), retention=ess(w2)/ess(base))
        return w2, diag, (w1, p, q, b1, b2, factor)


def features(a):
    require(a.adult.all() and a.RIDRETH3.isin([1,2,3,4,6,7]).all(), 'Unexpected race or domain')
    age = (a.RIDAGEYR-50)/20
    base = dict(age=age, age2=age**2, female=a.RIAGENDR.eq(2),
                employed=a.OCD150.isin([1,2]), job_unknown=~a.OCD150.isin([1,2,3,4]))
    x1 = pd.DataFrame(dict(**base, household=a.DMDHHSIZ-3, foreign=a.DMDBORN4.eq(2),
                           birth_unknown=~a.DMDBORN4.isin([1,2]),
                           **{f'race_{k}':a.RIDRETH3.eq(k) for k in [2,3,4,6,7]},
                           sleep=a.clock_valid, D0=a.D.where(a.clock_valid,0),
                           M0=a.M.where(a.clock_valid,0)), dtype=float)
    x2 = pd.DataFrame(dict(**base, Y_over5=a.Y/5), dtype=float).loc[a.phq_valid]
    require(np.isfinite(x1).all().all() and np.isfinite(x2).all().all(), 'Feature missing')
    return Response(np.ascontiguousarray(x1),
                    np.ascontiguousarray(x2), a.phq_valid.to_numpy(), a.clock_valid[a.phq_valid].to_numpy(),
                    list(x1), list(x2))


def balance(stage, covs, include, weight, new):
    rows = []
    for label, x in covs.items():
        x = np.asarray(x, dtype=float)
        ok = np.isfinite(x)
        use = ok & include
        require(use.any(), 'No support')
        mean = np.average(x[ok], weights=weight[ok])
        sd = np.sqrt(np.average((x[ok]-mean)**2, weights=weight[ok]))
        old = np.average(x[use], weights=weight[use])
        after = np.average(x[use], weights=new[ok[include]])
        binary = np.isin(x[ok],[0,1]).all()
        gap = binary and len(np.unique(x[ok]))>len(np.unique(x[use]))
        rows.append(dict(stage=stage, feature=label, target_n=ok.sum(), retained_n=use.sum(),
                         target=mean, before=old, after=after, reference_sd=sd,
                         smd_before=(old-mean)/sd if sd else np.nan,
                         smd_after=(after-mean)/sd if sd else np.nan,
                         constant=sd==0, lost_category=gap,
                         positive_cases=x[ok].sum() if binary else np.nan,
                         retained_cases=x[use].sum() if binary else np.nan))
    return rows


def diagnose(d, out):
    lock = dict(timestamp=utc(), config_sha256=sha(SPEC), code_sha256=sha(__file__), settings=CFG)
    save(out/'model_lock.json',lock)
    a = d[d.adult]
    model = features(a)
    w = a.w.to_numpy()
    r,s = model.ok,model.sleep
    grid = pd.crosstab(a.phq_valid,a.clock_valid)
    require(grid.values.tolist()==[[28,854],[115,5340]],'Missingness changed')
    grid.to_csv(out/'missingness.csv')
    w2, diag, (w1,p,q,b1,b2,factor) = model.solve(w)
    v = w[r][s]
    x = dict(zip(model.names1, model.x1.T))
    x['race_1'] = a.RIDRETH3.eq(1)
    common = {k:np.asarray(t)[r] for k,t in x.items() if k not in ('D0','M0','sleep')}
    x.update(D_available=a.D,M_available=a.M)
    common.update(Y=a.Y[r],A=a.A[r])
    bal = table(out,'balance',balance(1,x,r,w,w1)+balance(2,common,s,w1,w2))
    table(out,'response_coefficients',[dict(stage=i,term=k,coefficient=b)
          for i,names,coef in [(1,model.names1,b1),(2,model.names2,b2)]
          for k,b in zip(['intercept']+names,coef,strict=True)])
    table(out,'weight_distribution',[dict(measure=k,n=len(t),mean=t.mean(),
           **dict(zip(['min','q01','q05','q25','q50','q75','q95','q99','max'],
                      np.quantile(t,[0,.01,.05,.25,.5,.75,.95,.99,1]))))
          for k,t in dict(p1=p,p2=q,adult=w,phq_w=w[r],w1=w1,complete=v,adjusted=w2,
                          multiplier=factor,factor1=1/p,factor2=1/q).items()])
    diag.update(ess_main=ess(v),ess_phq=ess(w[r]),ess_stage1=ess(w1),
                min_p=min(p.min(),q.min()),max_abs_smd=bal.smd_after.abs().max(),
                zero_or_one_predictions=int(np.isin(np.r_[p,q],[0,1]).sum()),
                lost_categories=bal.loc[bal.lost_category,'feature'].tolist(),
                phq_none=(a.item_count==0).sum(),phq_partial=a.item_count.between(1,8).sum(),
                missing_PHQ_weight_share=w[~r].sum()/w.sum(),
                missing_sleep_weight_share=w[r][~s].sum()/w[r].sum(),
                missing_sleep_A=a.A[r][~s].sum(),
                eligibility='unknown; no inference of universal eligibility from DPQ row',
                support_note='OCD150 unknown is a single adult; sparse cells cannot establish MAR or positivity.',
                config_sha256=sha(SPEC), assessed=utc())
    limits = [diag['min_p']<WARN['min_p'],diag['max_factor']>WARN['max_factor'],
              diag['retention']<WARN['min_ess_retention'],diag['max_abs_smd']>WARN['max_abs_smd']]
    diag['alerts'] = [k for k,bad in zip(WARN,limits) if bad]
    diag['status'] = 'REVIEW' if any(limits) or diag['lost_categories'] else 'PASS_WITH_SPARSE_CELL_NOTE'
    save(out/'diagnostics.json',diag)
    require(diag['phq_none']==818 and diag['phq_partial']==64 and diag['missing_sleep_A']==40,'Eligibility counts')
    return model,w2,diag
