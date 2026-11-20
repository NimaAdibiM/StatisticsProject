"""Approved supplementary descriptive checks. No hypothesis tests or PHQ-8 cutoff.

Scientifically approved by user, decisions 1-16. This module never changes raw,
prepared, legacy Phase 1, or archived Work A files.
"""
from __future__ import annotations
import csv,gzip,json,math
from pathlib import Path
import numpy as np
from .inputs import ADULT, require, sha256
def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")

def write_csv(path, rows):
    require(bool(rows), "Cannot save empty supplement table")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

APPROVALS={
 1:"US civilian noninstitutionalized adults age >=18; SEQN person unit",
 2:"DEMO,SLQ,DPQ,BMX,OCQ five XPT files; OCQ future contextual",
 3:"Separate complete-case PHQ/sleep and BMI samples; missing-clock sensitivity",
 4:"Y=PHQ-9, D=absolute duration difference, M=circular midpoint distance; age and sex covariates",
 5:"A: Y>=10 screening only, not diagnosis",
 6:"D=absolute nonwork-minus-work main sleep interval duration; signed retained",
 7:"M=shortest circular midpoint separation in [0,12]; no sleep debt correction",
 8:"B: M>=1 h; C: D>=1 h; sensitivity >=0.5,>=1,>1,>=2",
 9:"Raw and WTMEC2YR weighted descriptive probabilities, without population inference claim",
 10:"Complete 2x2, conditional, Bayes and empirical independence for A-B and A-C",
 11:"Sex and four age groups; descriptive only",
 12:"20-person partition counting A: binomial approximation and finite hypergeometric exact model",
 13:"BMI histogram/QQ/IQR normal diagnostics; retain valid outliers; add D/M histograms",
 14:"Y,D,M empirical mean, variance N and N-1, SD; Y full PMF",
 15:"Both Y-D and Y-M scatter/covariances; weighted descriptive cross-check; no adjusted winner claim",
 16:"Y8 minus DPQ030; directional sleep sensitivity; two 12-hour antipodal midpoint ties excluded only from signed M",
}


def _moments(a, weights=None):
    x=np.asarray(a,dtype=float)
    require(x.size>1 and np.isfinite(x).all(),"Invalid sample for moments")
    if weights is None:
        mean=float(np.mean(x))
        variance=float(np.mean((x-mean)**2))
        denom=x.size
    else:
        w=np.asarray(weights,dtype=float)
        require(w.size==x.size and (w>0).all() and np.isfinite(w).all(),"Invalid weights")
        mean=float(np.average(x,weights=w))
        variance=float(np.average((x-mean)**2,weights=w))
        denom=float(np.sum(w))
    require(variance>=0 and math.isfinite(variance),"Variance invalid")
    return dict(n=int(x.size),mean=mean,variance_n=variance,sd_n=math.sqrt(variance),
                sample_variance_n_minus_1=float(np.var(x,ddof=1)) if weights is None else None,
                denominator=denom)


def _relation(a,b,w=None):
    x=np.asarray(a,dtype=float);y=np.asarray(b,dtype=float)
    require(x.size==y.size and x.size>1 and np.isfinite(x).all() and np.isfinite(y).all(),"Invalid pair")
    if w is None:
        avgx=float(x.mean());avgy=float(y.mean())
        cov=float(np.mean((x-avgx)*(y-avgy)))
        vx=float(np.mean((x-avgx)**2));vy=float(np.mean((y-avgy)**2))
        chk=float(np.mean(x*y)-avgx*avgy)
    else:
        w=np.asarray(w,dtype=float)
        avgx=float(np.average(x,weights=w));avgy=float(np.average(y,weights=w))
        cov=float(np.average((x-avgx)*(y-avgy),weights=w))
        vx=float(np.average((x-avgx)**2,weights=w));vy=float(np.average((y-avgy)**2,weights=w))
        chk=float(np.average(x*y,weights=w)-avgx*avgy)
    require(math.isclose(cov,chk,abs_tol=1e-10),"Independent covariance cross-product mismatch")
    return dict(n=int(x.size),covariance=cov,correlation_descriptive=cov/math.sqrt(vx*vy) if vx*vy>0 else None,
                crossproduct_identity=chk,mean_predictor=avgx,mean_response=avgy)


def _histogram(values,out,title,name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.4))
    ax.hist(values,bins='fd',edgecolor='white',alpha=.9)
    ax.set_xlabel('Hours');ax.set_ylabel('Participants (unweighted)');ax.set_title(title)
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    dest=out/name
    fig.savefig(dest,dpi=245)
    plt.close(fig)
    return dest


def calculate(root:Path):
    source=root/ADULT
    with gzip.open(source,'rt',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==8153,"Unexpected adult population")
    main=[r for r in rows if r['sample_main']=='True']
    require(len(main)==5340 and len({r['SEQN'] for r in main})==len(main),"Main cohort mismatch")
    def number(r,k):return float(r[k])
    Y=np.array([number(r,'phq9') for r in main])
    D=np.array([abs(number(r,'duration_diff_clock_h')) for r in main])
    M=np.array([number(r,'midpoint_diff_abs_h') for r in main])
    deltaD=np.array([number(r,'duration_diff_clock_h') for r in main])
    deltaM=np.array([number(r,'midpoint_diff_signed_h') for r in main])
    W=np.array([number(r,'WTMEC2YR') for r in main])
    Y8=np.array([sum(number(r,k) for k in ('DPQ010','DPQ020','DPQ040','DPQ050','DPQ060','DPQ070','DPQ080','DPQ090')) for r in main])
    require(all(0<=v<=24 for v in Y8) and np.array_equal(Y8+np.array([number(r,'DPQ030') for r in main]),Y),
            "Y8 score reconstruction disagrees with Y")
    require(all(r['phq_no_sleep8']!='NA' and abs(number(r,'phq_no_sleep8')-v)<1e-12 for r,v in zip(main,Y8)),
            "Y8 differs from prepared eight-item calculation")
    require((D>=0).all() and ((M>=0)&(M<=12)).all() and np.allclose(np.abs(deltaM),M),
            "Sleep difference reconstruction mismatch")
    nonantipodal=np.array([r['midpoint_antipodal']=='False' for r in main])
    require((~nonantipodal).sum()==2,"Midpoint 12-hour ties mismatch")
                                                                                        
    eligible=[r for r in rows if r['mec_weight_positive']=='True' and r['design_valid']=='True'
              and r['phq9_n_valid']=='9' and r['RIDSTATR']=='2' and r['RIAGENDR'] in ('1','2')]
    require(len(eligible)==5455 and sum(float(r['phq9'])>=10 for r in eligible)>=sum(Y>=10),
            "PHQ-only valid-domain mismatch")
    extras={
     'metadata':dict(status='CALCULATED_REQUIRES_LOCAL_WINDOWS_VALIDATION',source_path=ADULT.as_posix(),
         source_sha256=sha256(source),approved_decisions=APPROVALS,
         scientific_scope='Descriptive supplements. No population inference, causation or clinical diagnosis.'),
     'sample_sensitivity':dict(phq_only_n=len(eligible),phq_only_A=int(sum(float(r['phq9'])>=10 for r in eligible)),
         phq_only_A_rate=float(np.mean([float(r['phq9'])>=10 for r in eligible])),
         main_n=len(main),main_A=int(np.sum(Y>=10)),main_A_rate=float(np.mean(Y>=10)),
         excluded_after_phq_valid=len(eligible)-len(main),
         note='Selection sensitivity is not a correction for missing-data bias.'),
     'moments':{k:{'raw':_moments(a),'weighted_descriptive':_moments(a,W)} for k,a in
                [('Y_PHQ9',Y),('D_duration_abs_h',D),('M_midpoint_abs_h',M),('Y8_without_sleep_item',Y8)]},
     'relationships':{},
     'signed_sensitivity':dict(nonantipodal_midpoint_n=int(nonantipodal.sum()),antipodal_excluded_only_signed_M=int((~nonantipodal).sum()),
          signed_duration_positive_n=int(np.sum(deltaD>0)),signed_duration_negative_n=int(np.sum(deltaD<0)),
          signed_duration_zero_n=int(np.sum(deltaD==0)),
          signed_midpoint_positive_n=int(np.sum(deltaM[nonantipodal]>0)),
          signed_midpoint_negative_n=int(np.sum(deltaM[nonantipodal]<0)),
          signed_midpoint_zero_n=int(np.sum(deltaM[nonantipodal]==0))),
     'note':'Y8 has 0..24 range and no transferred clinical cutoff; signed midpoint at exactly 12 h is undefined.'
    }
    pairs=[('Y-D',D,Y,nonantipodal*0+True),('Y-M',M,Y,nonantipodal*0+True),
           ('Y8-D',D,Y8,nonantipodal*0+True),('Y8-M',M,Y8,nonantipodal*0+True),
           ('Y-signedD',deltaD,Y,nonantipodal*0+True),
           ('Y-signedM',deltaM,Y,nonantipodal),
           ('Y8-signedD',deltaD,Y8,nonantipodal*0+True),
           ('Y8-signedM',deltaM,Y8,nonantipodal)]
    for name,x,y,keep in pairs:
        keep=np.asarray(keep,dtype=bool)
        extras['relationships'][name]={'raw':_relation(x[keep],y[keep]),
            'weighted_descriptive':_relation(x[keep],y[keep],W[keep])}
    out=root/'reports/phase2/local_science'
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'LOCAL_APPROVED_SCIENCE.json',extras)
    plots=root/'figures/phase2/local_science'
    plots.mkdir(parents=True,exist_ok=True)
    _histogram(D,plots,'Absolute sleep duration difference (D)','01_D_duration_hist.png')
    _histogram(M,plots,'Circular sleep midpoint difference (M)','02_M_midpoint_hist.png')
                                                   
    tab=[]
    for name,entry in extras['moments'].items():
        for perspective,mom in entry.items():tab.append(dict(variable=name,perspective=perspective,**mom))
    write_csv(out/'ALL_VARIABLE_MOMENTS.csv',tab)
    pairs=[]
    for name,entry in extras['relationships'].items():
        for perspective,relation in entry.items():pairs.append(dict(pair=name,perspective=perspective,**relation))
    write_csv(out/'CORRELATIONS_AND_COVARIANCES.csv',pairs)
    require(len(pairs)==16 and len(tab)==8,"Unexpected supplement row inventory")
    return extras


def appendix_pages(root:Path,qa:Path)->list[str]:
    """HTML appendix generated from fresh, approved scientific supplements."""
    o=json.loads((root/'reports/phase2/local_science/LOCAL_APPROVED_SCIENCE.json').read_text(encoding='utf-8'))
    m=o['moments'];r=o['relationships'];sample=o['sample_sensitivity'];sig=o['signed_sensitivity']
    def row(vals):return '<tr>'+''.join('<td>'+str(v)+'</td>' for v in vals)+'</tr>'
    def table(head,entries):return '<table><thead>'+row(head)+'</thead><tbody>'+''.join(map(row,entries))+'</tbody></table>'
    def sh(title,body):return '<section class="sheet"><h2>'+title+'</h2>'+body+'</section>'
    def f(x):return f'{x:.4f}'
    p=[]
    p.append(sh('تعریف‌های تأییدشده و شاخص‌های خواب',
     '<p>۱۶ تصمیم علمی پس از تأیید کاربر تثبیت شد. Y نمرهٔ خام PHQ-9 (۰ تا ۲۷)، D قدرمطلق اختلاف طول دورهٔ اصلی خواب و M کوتاه‌ترین فاصلهٔ چرخه‌ای دو نقطهٔ میانی خواب (۰ تا ۱۲ ساعت) است.</p>'
     '<p>سن (RIDAGEYR) و جنس ثبت‌شده (RIAGENDR) برای مقایسهٔ تعدیل‌شدهٔ فاز چهارم نگه داشته می‌شوند. معیار اصلی از قدر مطلق استفاده می‌کند؛ جهتِ اختلاف فقط در حساسیت بررسی می‌شود.</p>'
     '<p>A: Y≥10 آستانهٔ غربالگری، نه تشخیص؛ B: M≥۱ ساعت؛ C: D≥۱ ساعت. مقادیر ساعت از شروع خواب و پایان آن در روز کاری و غیرکاری مشتق می‌شوند، نه مجموع قطعی خواب ۲۴ ساعته.</p>'
     '<p>این فاز نقشِ توصیفی و احتمالاتی دارد و اختلاف کوواریانس خام هیچ شاخصی را برندهٔ نهایی معرفی نمی‌کند.</p>'))
    rows=[]
    for name in ('Y_PHQ9','D_duration_abs_h','M_midpoint_abs_h','Y8_without_sleep_item'):
        a=m[name]['raw'];w=m[name]['weighted_descriptive']
        rows.append((name,str(a['n']),f(a['mean']),f(a['variance_n']),f(a['sd_n']),f(w['mean']),f(w['variance_n'])))
    body='<p>هر سه متغیر اصلی روی همان نمونهٔ ۵۳۴۰ نفری؛ واریانس تجربی با مخرج N و نسخهٔ وزن‌دار با مخرج مجموع WTMEC2YR محاسبه می‌شود. امید و واریانس نمرهٔ Y از PMF اصلی هم بازشماری شده‌اند.</p>'
    body+=table(['متغیر','N','میانگین','واریانس','SD','میانگین وزنی','واریانس وزنی'],rows)
    for name,filename in [('D — تغییر طول خواب','01_D_duration_hist.png'),('M — تغییر نقطهٔ میانی','02_M_midpoint_hist.png')]:
        target=root/'figures/phase2/local_science'/filename
        import os
        rel=Path(os.path.relpath(target,qa)).as_posix()
        body+=f'<figure class="compact"><img src="{rel}" alt="{name}"><figcaption>هیستوگرام توصیفی خام {name}</figcaption></figure>'
    p.append(sh('ممان‌های سه متغیر و توزیع‌های خواب',body))
    rows=[]
    for key in ('Y-D','Y-M','Y8-D','Y8-M','Y-signedD','Y-signedM','Y8-signedD','Y8-signedM'):
        a=r[key]['raw'];w=r[key]['weighted_descriptive']
        rows.append((key,a['n'],f(a['covariance']),f(w['covariance']),f(a['correlation_descriptive']),f(w['correlation_descriptive'])))
    body='<p>نمرهٔ Y8 از جمع هشت گویهٔ PHQ به‌جز DPQ030 ساخته شده است (۰ تا ۲۴) و آستانهٔ تشخیصی PHQ-9 به آن منتقل نشده است. کوواریانس مقیاس‌وابسته است و همبستگی در این جدول فقط توصیفی است.</p>'
    body+=table(['زوج','N','کوواریانس خام','کوواریانس وزنی','r خام','r وزنی'],rows)
    body+=f'<p>در حساسیت جهت‌دار M، فقط {sig["antipodal_excluded_only_signed_M"]} موردِ اختلاف دقیقاً ۱۲ساعته کنار رفته‌اند؛ نمونهٔ تحلیل اصلی و D دست نخورده‌اند.</p>'
    body+='<p>جهت خواب بیش/کم‌تر در روز غیرکاری و زودتر/دیرترشدن نقطهٔ میانی، می‌توانند رفتار متفاوتی داشته باشند. این بررسی تفسیر جهت را ممکن می‌کند اما شاهد علیت یا برتری تعدیل‌شده نیست.</p>'
    p.append(sh('حساسیت گویهٔ خواب و جهت تغییر',body))
    body='<p>برای شناسایی اثر احتمالی انتخاب افرادِ دارای ساعت خواب معتبر، نسبت A در نمونهٔ واجد PHQ پیش از شرط خواب با نسبت A در نمونهٔ اصلی مقایسه شد.</p>'
    body+=table(['دامنه','N','افراد با A','نسبت خام'],[
      ('PHQ معتبر، قبل از شرط ساعت خواب',sample['phq_only_n'],sample['phq_only_A'],f'{100*sample["phq_only_A_rate"]:.2f}%'),
      ('PHQ و ساعت خواب معتبر',sample['main_n'],sample['main_A'],f'{100*sample["main_A_rate"]:.2f}%')])
    body+=f'<p>{sample["excluded_after_phq_valid"]} نفر پس از شرط اطلاعات خواب کنار رفته‌اند. این اختلافِ توصیفی به‌تنهایی انتخاب‌گری را اصلاح نمی‌کند.</p>'
    body+='<p>نسبت‌های وزن‌دار روی همین افراد، تخمین توصیفیِ وزن‌دارند؛ وزن MEC سوگیری ناپاسخ گویه‌ای را لزوماً رفع نمی‌کند. SDMVSTRA و SDMVPSU برای استنباط طراحی‌محور فازهای بعد محفوظ‌اند.</p>'
    body+='<p>منابع: کدبوک‌های CDC برای DEMO_L، DPQ_L، SLQ_L، BMX_L؛ سند درس amarpr.pdf بخش ۶؛ جداول محاسباتی خروجی محلی.</p>'
    p.append(sh('حساسیت انتخاب دادهٔ کامل و وزن‌دهی',body))
    return p
