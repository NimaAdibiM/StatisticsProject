"""Independent stdlib-only raw-clock/PHQ re-derivation of approved extensions.

Never imports the production local_science module or its helpers. Provides a
separate numeric implementation, not a restatement of output assertions.
"""
from __future__ import annotations
import csv,gzip,json,math
from pathlib import Path

REL='data/processed/local_20261103T142809_850028Z/nhanes_prepared_adult18.csv.gz'
ITEMS=('DPQ010','DPQ020','DPQ030','DPQ040','DPQ050','DPQ060','DPQ070','DPQ080','DPQ090')


def mean_and_cov(x,y,weights=None):
    if weights is None:weights=[1.0]*len(x)
    total=math.fsum(weights)
    mx=math.fsum(a*w for a,w in zip(x,weights))/total
    my=math.fsum(b*w for b,w in zip(y,weights))/total
    cov=math.fsum(w*(a-mx)*(b-my) for a,b,w in zip(x,y,weights))/total
    vx=math.fsum(w*(a-mx)**2 for a,w in zip(x,weights))/total
    vy=math.fsum(w*(b-my)**2 for b,w in zip(y,weights))/total
    corr=cov/math.sqrt(vx*vy) if vx*vy>0 else None
    return mx,my,cov,vx,vy,corr


def verify(root:Path) -> dict:
    data=json.loads((root/'reports/phase2/local_science/LOCAL_APPROVED_SCIENCE.json').read_text(encoding='utf-8'))
    with gzip.open(root/REL,'rt',encoding='utf-8-sig',newline='') as f:
        records=[r for r in csv.DictReader(f) if r['sample_main']=='True']
    if len(records)!=5340:raise ValueError('Local oracle: wrong sample size')
    rows=[];checks=0
    def check(a,b,label,eps=1e-9):
        nonlocal checks
        if not math.isclose(a,b,rel_tol=0,abs_tol=eps):raise ValueError(f'Local oracle {label}: {a} vs {b}')
        checks+=1
    for r in records:
        score=sum(int(r[k]) for k in ITEMS)
        score8=score-int(r['DPQ030'])
        bedw,wakew,bedf,wakef=(int(r[k+'_minutes']) for k in ('SLQ300','SLQ310','SLQ320','SLQ330'))
        durw=(wakew-bedw)%1440;durf=(wakef-bedf)%1440
        midw=(bedw+durw/2)%1440;midf=(bedf+durf/2)%1440
        gap=abs(midf-midw);M=min(gap,1440-gap)/60
        deltaD=(durf-durw)/60
        signedM=((midf-midw+720)%1440-720)/60
        check(score,float(r['phq9']),'PHQ score',0)
        check(score8,float(r['phq_no_sleep8']),'Y8 score',0)
        check(abs(deltaD),abs(float(r['duration_diff_clock_h'])),'D from clocks')
        check(M,float(r['midpoint_diff_abs_h']),'M from clocks')
        if not math.isclose(M,12):check(signedM,float(r['midpoint_diff_signed_h']),'signed circular shift')
        rows.append(dict(Y=float(score),Y8=float(score8),D=abs(deltaD),M=M,dD=deltaD,dM=signedM,
                         w=float(r['WTMEC2YR']),antipodal=math.isclose(M,12)))
    if sum(x['antipodal'] for x in rows)!=2:raise ValueError('Local oracle antipodal cases mismatch')
    for k,var in [('Y_PHQ9','Y'),('D_duration_abs_h','D'),('M_midpoint_abs_h','M'),('Y8_without_sleep_item','Y8')]:
        x=[r[var] for r in rows]
        for perspective in ('raw','weighted_descriptive'):
            w=None if perspective=='raw' else [r['w'] for r in rows]
            mean,_,_,varx,_,_=mean_and_cov(x,x,w)
            observed=data['moments'][k][perspective]
            check(mean,observed['mean'],'moment mean '+k)
            check(varx,observed['variance_n'],'moment variance '+k)
            check(math.sqrt(varx),observed['sd_n'],'moment sd '+k)
    for pair,xkey,ykey,omit in [('Y-D','D','Y',False),('Y-M','M','Y',False),
              ('Y8-D','D','Y8',False),('Y8-M','M','Y8',False),
              ('Y-signedD','dD','Y',False),('Y-signedM','dM','Y',True),
              ('Y8-signedD','dD','Y8',False),('Y8-signedM','dM','Y8',True)]:
        chosen=[r for r in rows if not omit or not r['antipodal']]
        x=[r[xkey] for r in chosen];y=[r[ykey] for r in chosen]
        for perspective in ('raw','weighted_descriptive'):
            w=None if perspective=='raw' else [r['w'] for r in chosen]
            mx,my,cov,vx,vy,corr=mean_and_cov(x,y,w)
            target=data['relationships'][pair][perspective]
            check(cov,target['covariance'],'covariance '+pair)
            check(mx,target['mean_predictor'],'predictor '+pair)
            check(my,target['mean_response'],'response '+pair)
            if corr is not None:check(corr,target['correlation_descriptive'],'correlation '+pair)
    status=dict(status='PASS',checks=checks,cohort_n=len(rows),antipodal_n=2,
      method='Pure-Python raw clock and PHQ rederivation; weighted cross-deviation identities; independent of production estimators',
      note='Prepared CSV is independently validated against five original XPTs in Work A and B oracles.')
    (root/'reports/phase2/local_science/LOCAL_INDEPENDENT_ORACLE.json').write_text(
        json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return status

if __name__=='__main__':
    import os
    print(verify(Path(os.getcwd())))
