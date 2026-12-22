import csv, hashlib, json, sys
from pathlib import Path
import fitz
from collections import Counter

data, pdf = map(Path,sys.argv[1:3])
def read(name):
    return list(csv.DictReader((data/(name+'.csv')).open(encoding='utf8')))
def obj(name):
    return json.loads((data/name).read_text(encoding='utf8'))
def get(name,key,field='parameter'):
    matches=[r for r in read(name) if r[field]==key]
    assert len(matches)==1,(name,key)
    return matches[0]
iv,diag=obj('input_validation.json'),obj('diagnostics.json')
ct=iv['counts']
coverage=iv['coverage']['main']
derived={
    'main_design':coverage['stratum_psu']-coverage['strata'],
    'max_srs_error':max(abs(float(r['se'])-float(r['theory']))/float(r['theory']) for r in read('srs') if r['parameter'] in ('mu','pA')),
    'rM':float(get('estimates','rM')['estimate'])**2,
    'rD':float(get('estimates','rD')['estimate'])**2,
    'adult_design-phq_valid_adult_design':ct['adult_design']-ct['phq_valid_adult_design'],
    'phq_valid_adult_design-main':ct['phq_valid_adult_design']-ct['main'],
    'missing_sleep_A_rate':diag['missing_sleep_A']/(ct['phq_valid_adult_design']-ct['main'])
}
keys={'groups':'group','pairwise':'contrast','omnibus':'test'}
def raw(r):
    s,k,f=r['source'],r['row'],r['field']
    if s=='derived': return derived[k]
    if s.endswith('.json'):
        a=obj(s)
        return (a if k=='/' else a[k])[f]
    if s=='srs':
        n,p=k.split('/')
        return next(q[f] for q in read(s) if q['n']==n and q['parameter']==p)
    if s=='sensitivity':
        case,p=k.split('/')
        return next(q[f] for q in read(s) if q['case']==case and q['parameter']==p)
    return get(s,k,keys.get(s,'parameter'))[f]
doc=fitz.open(pdf)
assert len(doc)==12
texts=[p.get_text() for p in doc]
records=list(csv.DictReader(pdf.with_suffix('.numbers.csv').open(encoding='utf8')))
for r in records:
    v=float(raw(r))*float(r['scale'])
    digits=int(r['digits'])
    expected=f'{v:.{digits}f}' if digits>=0 else f'{v:.2e}'
    assert expected==r['printed'],(r,expected)
    assert expected in texts[int(r['page'])-1],(r,expected,'not shown in PDF')
# Non-table claims: validate fixed counts, replicates, seed and the conclusions.
boot=obj('bootstrap_checks.json')
assert boot['draws']==5000 and boot['seed']==403100387 and boot['unique_patterns']==4639
assert boot['official_failures']==boot['refit_failures']==0 and boot['refit_success']==5000
assert all(int(r['valid'])==5000 and int(r['invalid'])==0 for r in read('srs'))
assert {int(r['n']) for r in read('srs')}=={30,100,500,1000}
assert (coverage['strata'],coverage['stratum_psu'])==(15,30)
assert all(float(r['holm'])<.05 for r in read('tests'))
assert all(float(r['p'])<.05 for r in read('omnibus'))
assert [r['contrast'] for r in read('pairwise') if float(r['holm'])<.05]==['G11-G00']
for k in ('dr','dR2'):
    for s in ('estimates','bootstrap','ipw_sensitivity'):
        a=get(s,k)
        for lo,hi in ([('lo','hi')] if s=='estimates' else [('t_lo','t_hi'),('pct_lo','pct_hi')]):
            assert float(a[lo])<=0<=float(a[hi])
assert diag['status']=='REVIEW' and diag['lost_categories']==['job_unknown']
b=read('balance')
assert len({(r['stage'],r['feature']) for r in b})==len(b)
def finite(x):
    return x not in ('','nan','NaN')
rows=[r for r in b if finite(r['smd_before']) and finite(r['smd_after'])]
assert abs(max(abs(float(r['smd_after'])) for r in rows)-diag['max_abs_smd'])<1e-12
expected_files=obj('manifest.json')
verified=0
for f,h in expected_files.items():
    p=data/f
    if p.is_file():
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h,(f,'hash mismatch')
        verified+=1
print(json.dumps({'status':'PASS','pages':len(doc),'values_recomputed_and_found_in_pdf':len(records),'values_per_page':dict(Counter(r['page'] for r in records)),'fixed_result_claims_checked':True,'plot_pair_inputs_unique':True,'paired_features':len(rows),'source_manifest_files_verified':verified,'sha256_pdf':hashlib.sha256(pdf.read_bytes()).hexdigest(),'limitation':'Checks rounded numbers against frozen aggregate results, not a new execution of the scientific analysis.'},indent=2))
