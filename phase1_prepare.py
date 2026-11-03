"""NHANES 2021-2023 preparation only. Run from any cwd; no raw-file writes.

Exit 0: completed with PASS/WARN; exit 1: failed, consult checks.csv/failure.txt.
Every run has a fresh directory; latest.json advances only after completion.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from cdc_codebook import parse_codebook
from codebook_schema import compare_codebook_schema
from cdc_provenance import evidence_checks
from derive import PHQ, CLOCKS, parse_clock, derive_variables, add_sample_flags
from derived_integrity import validate_derived_outputs
from xpt_audit import read_xpt_independent
from numeric_integrity import compare_numeric_column
from column_inventory import build_column_inventory
from join_audit import pairwise_coverage, component_join_coverage
from quality_rules import bmi_missing_dependency, bmi_category_missing_dependency
from structure_audit import (semantic_row, verify_semantic_registry, identifier_metrics,
                             file_scope_metrics, DERIVED)
from reproducibility import capture_environment, record_report_artifacts

FILES=['DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L']
ROOT=Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n',encoding='utf-8')


def write_csv(path,rows):
    pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig',lineterminator='\n')


class Audit:
    def __init__(self,path): self.path=path; self.rows=[]
    def check(self,area,name,ok,actual,expected,warning=False,fatal=True):
        status='PASS' if ok else ('WARN' if warning else 'FAIL')
        self.rows.append(dict(area=area,control=name,status=status,actual=str(actual),expected=str(expected)))
        write_csv(self.path/'checks.csv',self.rows)
        if status=='FAIL' and fatal: raise ValueError(f'{area}/{name}: {actual}; expected {expected}')
    def rate(self,area,name,mask,denominator,note='flag only; retained'):
        count=int(mask.sum()); n=int(denominator)
        self.rows.append(dict(area=area,control=name,status='WARN' if count else 'PASS',
                             actual=f'{count}/{n} ({100*count/n:.6f}%)' if n else '0/0 (undefined)',expected=note))


def norm(s): return ' '.join(str(s).replace('’',"'").split()).casefold()


def missing_mask(s):
    return s.isna() | (s.astype(str).str.strip().eq('') if not pd.api.types.is_numeric_dtype(s) else False)


def code_mask(s,row):
    code=row['code']; desc=row['description'].lower()
    if 'missing'==desc: return missing_mask(s)
    if 'value was recorded' in desc:
        return s.map(lambda x:parse_clock(x)[1]=='valid')
    try:
        number=float(code)
        return s.eq(number) if pd.api.types.is_numeric_dtype(s) else s.astype(str).str.strip().eq(code)
    except ValueError: pass
    import re
    m=re.fullmatch(r'(-?\d+(?:\.\d+)?) to (-?\d+(?:\.\d+)?)',code)
    if m: return s.between(float(m[1]),float(m[2]))
    raise ValueError(f'Unsupported CDC table code: {code!r}, {desc!r}')


def basic_status(s,spec):
    status=pd.Series('invalid',index=s.index,dtype='object')
    for row in spec['frequencies']:
        mask=code_mask(s,row); desc=row['description'].casefold()
        label='valid'
        if desc=='missing': label='missing'
        elif 'refused' in desc: label='refused'
        elif "don't know" in desc or 'do not know' in desc: label='dont_know'
        elif 'less then 3' in desc or 'less than 3' in desc or '14 hours or more' in desc: label='interval_censored'
        status.loc[mask]=label
    if not spec['frequencies']:
        status.loc[~missing_mask(s)]='valid';status.loc[missing_mask(s)]='missing'
    return status


def validate_id(d):
    return identifier_metrics(d)['valid']


def left_join(base,right,tag):
    if not validate_id(base) or not validate_id(right): raise ValueError('Invalid or duplicated SEQN')
    overlap=(set(base)-{'SEQN'}) & (set(right)-{'SEQN'})
    if overlap: raise ValueError(f'Unexpected overlapping variables: {overlap}')
    result=base.merge(right,on='SEQN',how='left',validate='one_to_one',sort=False,indicator='_merge_'+tag)
    result['in_'+tag]=result.pop('_merge_'+tag).eq('both')
    if len(result)!=len(base) or not result.SEQN.equals(base.SEQN): raise ValueError('Base rows/order changed')
    return result


def load_inputs(root,report,audit):
    manifest={}
    for line in (root/'data/SHA256SUMS.txt').read_text(encoding='ascii').splitlines():
        if line.strip():
            digest,name=line.split();
            if name in manifest: raise ValueError('Duplicate manifest entry')
            manifest[name]=digest
    audit.check('A','manifest_file_set',set(manifest)=={f+'.xpt' for f in FILES},list(manifest),FILES)
    official=json.loads((root/'docs/cdc/official_download_verification.json').read_text())
    official={r['file']:r for r in official}
    source_manifest=json.loads((root/'docs/cdc/snapshot_manifest.json').read_text())
                                                                                        
                                                                              
    for control,ok,observed,expected in evidence_checks(root, FILES):
        audit.check('A',control,ok,observed,expected)
    actual_raw={p.name for p in (root/'data/raw').glob('*') if p.suffix.lower()=='.xpt'}
    audit.check('A','raw_XPT_file_set',actual_raw=={f+'.xpt' for f in FILES},sorted(actual_raw),[f+'.xpt' for f in FILES])
    data={}; books={}; structure=[]; dictionary=[]; decoding=[]; frequency=[]; raw_quality=[]; provenance=[]; codebook_structure=[]; identifier_rows=[]
    for f in FILES:
        p=root/'data/raw'/f'{f}.xpt'; digest=sha(p)
        audit.check('A',f+'_sha256_bundle',digest==manifest[p.name],digest,manifest[p.name])
        ref=official[f]
        audit.check('A',f+'_sha256_CDC_archived_verification',digest==ref['official_sha256'] and ref['header_ok'],digest,ref['official_sha256'])
        hp=root/'docs/cdc'/f'{f}.htm'
        audit.check('A',f+'_codebook_snapshot_hash',sha(hp)==source_manifest[f]['sha256'],sha(hp),source_manifest[f]['sha256'])
        provenance.append(dict(file=p.name,bytes=p.stat().st_size,sha256=digest,**{k:v for k,v in ref.items() if k!='file'},
                               codebook_url=source_manifest[f]['url'],codebook_sha256=sha(hp),
                               provenance='local hash matches independently downloaded CDC bytes at recorded timestamp; not a CDC-signed hash'))
                                                                                       
                                                                              
                                                         
        independent,fields,tags=read_xpt_independent(p,expected_member=f)
        d,meta=pyreadstat.read_xport(str(p),encoding='WINDOWS-1252')
        audit.check('A',f+'_independent_full_shape',list(d)==list(independent) and len(d)==len(independent['SEQN']) and list(meta.column_names)==list(d) and meta.number_columns==len(fields),d.shape,(len(independent['SEQN']),len(fields)))
        secondary=pd.read_sas(p,format='xport',encoding='cp1252')
        audit.check('A',f+'_pandas_shape',d.shape==secondary.shape,d.shape,secondary.shape)
        for field in fields:
            c=field['name']; a=d[c]; raw=pd.Series(independent[c],index=d.index)
            if field['kind']=='numeric':
                diagnostic=compare_numeric_column(a,independent[c],tags[c])
                secondary_mismatch=~((a==secondary[c]) | (a.isna() & secondary[c].isna()))
                audit.check('A',f+'_'+c+'_IBM_decode',diagnostic['mismatches']==0,diagnostic['mismatches'],0)
                missing_ok=(diagnostic['primary_missing']==diagnostic['raw_missing']==diagnostic['tagged_missing'])
                zero_ok=diagnostic['primary_zero']==diagnostic['raw_zero']
                audit.check('A',f+'_'+c+'_zero_and_SAS_missing',zero_ok and missing_ok,
                            f"zero={diagnostic['primary_zero']},missing={diagnostic['primary_missing']}",
                            f"raw_zero={diagnostic['raw_zero']},tags={tags[c]}")
                decoding.append(dict(file=f,variable=c,n=len(a),primary_zero=diagnostic['primary_zero'],raw_zero=diagnostic['raw_zero'],
                                     primary_missing=diagnostic['primary_missing'],sas_missing_tags=json.dumps(tags[c]),pandas_zero=int(secondary[c].eq(0).sum()),
                                     pandas_missing=int(secondary[c].isna().sum()),pandas_exact_mismatches=int(secondary_mismatch.sum()),
                                     pandas_at_real_zero=repr(sorted(secondary.loc[raw.eq(0),c].unique().tolist())),
                                     selected_reader='pyreadstat; checked against independent TS-140 decoder'))
            else:
                audit.check('A',f+'_'+c+'_character_decode',a.equals(raw),int(a.ne(raw).sum()),0)
                secondary_mismatch=a.ne(secondary[c])
            audit.check('A',f+'_'+c+'_pandas_diagnostic',not secondary_mismatch.any(),int(secondary_mismatch.sum()),0,warning=True)
                                                                            
                                                                            
        source_types=getattr(meta, 'readstat_variable_types', None)
        inventory=build_column_inventory(fields, d, readstat_types=source_types)
        audit.check('B',f+'_XPT_storage_inventory',len(inventory)==len(d.columns),
                    f'{len(inventory)} ordered columns, types/widths/offsets checked',len(d.columns))
        inventory_by_name={row['variable']:row for row in inventory}
        books[f]=parse_codebook(hp)
                                                                                
                                                                              
        schema=compare_codebook_schema(f,list(d.columns),books[f])
        audit.check('B',f+'_CDC_release_schema',schema['ok'],
                    schema['problems'] or 'exact documented release inventory',
                    'published variables equal XPT columns; known check items excluded')
        audit.check('B',f+'_CDC_document_order',schema['order_matches'],
                    schema['observed_xpt'],schema['expected_published'],warning=True)
        codebook_structure.extend(schema['rows'])
                                                                              
        semantic_check=verify_semantic_registry(f, list(d.columns), books[f])
        audit.check('B',f+'_semantic_required_variables',semantic_check['ok'],
                    semantic_check, 'all selected variables documented by same-cycle CDC codebook')
                                                                               
                                                                               
        id_stats=identifier_metrics(d)
        identifier_rows.append(dict(file=f,**id_stats))
        write_csv(report/'identifier_audit.csv',identifier_rows)
        audit.check('B',f+'_SEQN_valid_unique',id_stats['valid'],
                    id_stats, 'positive finite integral unique SEQN; missing and duplicate counts separate')
        audit.check('B',f+'_exact_duplicate_rows',id_stats['exact_duplicate_excess']==0,
                    id_stats['exact_duplicate_excess'], 0)
        audit.check('B',f+'_equal_payloads_are_not_duplicate_people',
                    id_stats['equal_payload_excess']>=id_stats['exact_duplicate_excess'],
                    id_stats['equal_payload_excess'], 'not an exclusion; equal answers allowed')
        structure.append(dict(file=f,rows=len(d),columns=len(d.columns),unique_seqn=d.SEQN.nunique(),
                              duplicate_id_excess=int(d.SEQN.duplicated().sum()),duplicate_id_rows=int(d.SEQN.duplicated(keep=False).sum()),
                              identical_row_excess=int(d.duplicated().sum()),identical_rows_all=int(d.duplicated(keep=False).sum()),
                              duplicate_payload_excess_excluding_identifier=int(d.drop(columns='SEQN').duplicated().sum()),
                              doc_only_variables=','.join(sorted(set(books[f])-set(d)))))
        for c in d:
            spec=books[f][c]; label=spec['info'].get('SAS Label','')
            primary_label=meta.column_names_to_labels[c]
            audit.check('B',f+'_'+c+'_label',norm(label)==norm(primary_label),primary_label,label,warning=True)
            dictionary.append(dict(file=f, **inventory_by_name[c], **semantic_row(f,c),
                                   sas_label=primary_label, cdc_label=label,
                                   meaning=spec['info'].get('English Text',''),
                                   instructions=spec['info'].get('English Instructions',''),
                                   target=spec['info'].get('Target',''),
                                   source_url=source_manifest[f]['url']+'#'+c))
            coverage=pd.Series(False,index=d.index)
            category_hits=pd.Series(0,index=d.index,dtype='int64')
            for row in spec['frequencies']:
                mask=code_mask(d[c],row); observed=int(mask.sum()); coverage |= mask
                category_hits += mask.astype('int64')
                frequency.append(dict(file=f,variable=c,code=row['code'],description=row['description'],expected_count=row['count'],
                                      observed_count=observed,denominator=len(d),percent=100*observed/len(d),status='PASS' if observed==row['count'] else 'FAIL'))
                audit.check('B',f+'_'+c+'_CDC_frequency_'+row['code'],observed==row['count'],observed,row['count'])
            if spec['frequencies']:
                                                                            
                                                                          
                audit.check('D',f+'_'+c+'_CDC_table_coverage',coverage.all(),int((~coverage).sum()),0)
                audit.check('D',f+'_'+c+'_CDC_table_exclusive',category_hits.eq(1).all(),
                            dict(uncovered=int(category_hits.eq(0).sum()),overlaps=int(category_hits.gt(1).sum())),
                            'each source value matches exactly one documented category')
            status=basic_status(d[c],spec)
            for k,n in status.value_counts().items():
                raw_quality.append(dict(file=f,variable=c,state=k,n=int(n),denominator=len(d),percent=100*n/len(d),
                                        denominator_definition='all records in this source file; no survey weighting'))
        data[f]=d
    for name,rows in [('provenance',provenance),('structure',structure),('raw_variable_dictionary',dictionary),
                      ('independent_decoder',decoding),('codebook_structure',codebook_structure),('codebook_frequencies',frequency),('raw_quality',raw_quality)]:write_csv(report/(name+'.csv'),rows)
    write_json(report/'codebook_parsed.json',books)
    write_csv(report/'derived_variable_semantics.csv',
              [dict(variable=k,measurement_scale=v[0],unit=v[1],analysis_role=v[2],
                    interpretation_caveat=v[3])
               for k,v in DERIVED.items()])
    return data,books


def merge_inputs(data,report,audit):
    """Preserve the DEMO universe; reconcile identities, coverage and row counts.

    Missing component *record* is measured by in_FILE; missing item value is
    assessed separately after a matched component record (audit_quality).
    """
    base=data['DEMO_L'].copy()
    base['in_DEMO_L']=True
    rows=[]; unmatched=[]; pairs=[]
    demo_ids=set(data['DEMO_L'].SEQN)
    scope_rows=[file_scope_metrics(data['DEMO_L'],data['DEMO_L'],'DEMO_L')]
    for i,f in enumerate(FILES):
        for g in FILES[i+1:]:
            row=pairwise_coverage(f,g,data[f].SEQN,data[g].SEQN)
            audit.check('C',f+'_'+g+'_pair_partition',
                        row['both']+row['left_only']==row['left_n'] and
                        row['both']+row['right_only']==row['right_n'],
                        (row['both'],row['left_only'],row['right_only']),
                        'both + side-only must equal each file count')
            pairs.append(row)
    for f in FILES[1:]:
        right=data[f]
        right_ids=set(right.SEQN)
        missing_in_component=demo_ids-right_ids
        missing_in_demo=right_ids-demo_ids
        for seq in sorted(missing_in_component):
            unmatched.append(dict(file=f,direction='DEMO_without_component',SEQN=int(seq)))
        for seq in sorted(missing_in_demo):
            unmatched.append(dict(file=f,direction='component_without_DEMO',SEQN=int(seq)))
        audit.check('C',f+'_no_orphan_ids',not missing_in_demo,len(missing_in_demo),0)
        scope=file_scope_metrics(data['DEMO_L'],right,f)
        scope_rows.append(scope)
        audit.check('B',f+'_component_inside_documented_nominal_scope',
                    scope['component_outside_nominal_scope_n']==0,
                    scope['component_outside_nominal_scope_n'],0)
        eligible_n=scope['nominal_eligible_n']
        no_file=scope['eligible_without_component_n']
        audit.rate('B',f+'_nominal_eligible_without_component',
                   pd.Series([True]*no_file+[False]*(eligible_n-no_file)),
                   eligible_n, 'eligibility does not imply participation; retain missing records')
        join_summary=component_join_coverage(f,
            'main' if f in ['SLQ_L','DPQ_L'] else 'auxiliary_only',
            demo_ids,right_ids,scope)
        n_before=len(base)
        base=left_join(base,right,f)
        join_summary['rows_before']=n_before
        join_summary['rows_after']=len(base)                                    
        observed_flags=base['in_'+f]
        expected_flags=base.SEQN.isin(right_ids)
        audit.check('C',f+'_presence_flag_matches_source',
                    observed_flags.equals(expected_flags),
                    int(observed_flags.sum()),int(expected_flags.sum()))
        audit.check('C',f+'_join_partitions_reconcile',
                    join_summary['matched']+join_summary['base_only']==len(data['DEMO_L']) and
                    join_summary['matched']+join_summary['component_only']==len(right) and
                    int(observed_flags.sum())==join_summary['matched'] and
                    len(missing_in_component)==join_summary['base_only'] and
                    len(missing_in_demo)==join_summary['component_only'],
                    (join_summary['matched'],join_summary['base_only'],join_summary['component_only']),
                    'matched + unmatched equals each source size and presence flag counts match')
        audit.check('C',f+'_preserve_DEMO',
                    len(base)==len(data['DEMO_L']) and
                    base.SEQN.equals(data['DEMO_L'].SEQN),
                    (n_before,len(base)),(len(data['DEMO_L']),len(data['DEMO_L'])))
        rows.append(join_summary)
    for c in ['SEQN','WTMEC2YR','WTINT2YR','SDMVSTRA','SDMVPSU']:
        audit.check('C',c+'_preserved',base[c].equals(data['DEMO_L'][c]),
                    'exact elementwise including missing','unchanged')
    write_csv(report/'joins.csv',rows)
    write_csv(report/'join_unmatched_ids.csv',unmatched)
    write_csv(report/'pairwise_coverage.csv',pairs)
    write_csv(report/'file_eligibility_audit.csv',scope_rows)
    return base


def eligibility(d,f,c):
    """Known age/MEC scope and explicit routing only. No invented reason for a blank."""
    state=pd.Series('in_scope',index=d.index,dtype='object')
    if f in ['SLQ_L','OCQ_L']:state.loc[d.RIDAGEYR.lt(16)]='outside_age_scope'
    if f=='DPQ_L':
        state.loc[d.RIDAGEYR.lt(18)]='outside_public_age_scope'
        state.loc[d.RIDAGEYR.ge(18)&d.RIDSTATR.ne(2)]='not_examined'
    if f=='BMX_L':
        state.loc[d.RIDSTATR.ne(2)]='not_examined'
        min_age={'BMXHT':2,'BMIHT':2,'BMXBMI':2,'BMDBMIC':2,'BMXLEG':8,'BMILEG':8,'BMXWAIST':2,'BMIWAIST':2,'BMXHIP':12,'BMIHIP':12}
        if c in min_age:state.loc[d.RIDAGEYR.lt(min_age[c])]='outside_age_scope'
        if c=='BMDBMIC':state.loc[d.RIDAGEYR.gt(19)]='outside_age_scope'
        if c in ['BMXARML','BMIARML','BMXARMC','BMIARMC']:
            state.loc[d.RIDAGEYR.eq(0)&d.RIDAGEMN.lt(2)]='outside_age_scope'
            state.loc[state.eq('in_scope')&d.RIDAGEYR.eq(0)&d.RIDAGEMN.isna()]='age_scope_uncertain'
                                                                             
        upper={'BMXHEAD':6,'BMIHEAD':6,'BMXRECUM':47,'BMIRECUM':47}
        if c in upper:
            limit=upper[c]
            known_old=d.RIDAGEYR.gt(limit//12) | d.RIDAGEMN.gt(limit)
            state.loc[known_old]='outside_age_scope'
    if f=='OCQ_L':
        employed=d.OCD150.isin([1,2]); status_known=d.OCD150.isin([1,2,3,4])
        if c=='OCQ180':
            state.loc[state.eq('in_scope') & status_known & d.OCD150.ne(1)]='routing_not_applicable'
            state.loc[state.eq('in_scope') & ~status_known]='routing_unknown'
        if c=='OCQ383':
            state.loc[state.eq('in_scope') & status_known & d.OCD150.ne(4)]='routing_not_applicable'
            state.loc[state.eq('in_scope') & ~status_known]='routing_unknown'
        if c=='OCQ215':
            state.loc[state.eq('in_scope') & status_known & ~employed]='routing_not_applicable'
            state.loc[state.eq('in_scope') & ~status_known]='routing_unknown'
        if c=='OCQ210':
            applicable=d.OCD150.eq(2) | (d.OCD150.eq(1)&(d.OCQ180.le(34)|d.OCQ180.isin([77777,99999])))
            unknown=~status_known | (d.OCD150.eq(1)&d.OCQ180.isna())
            state.loc[state.eq('in_scope') & ~applicable & ~unknown]='routing_not_applicable'
            state.loc[state.eq('in_scope') & unknown]='routing_unknown'
    if f=='DPQ_L' and c=='DPQ100':
        positive=d[PHQ].isin([1,2,3]).any(axis=1); zero=d[PHQ].eq(0).all(axis=1)
        state.loc[state.eq('in_scope')&zero]='routing_not_applicable'
        state.loc[state.eq('in_scope')&~zero&~positive]='routing_unknown'
    return state


def audit_quality(d,books,report,audit):
    quality=[]; detail=[]; events=[]
    def flag(name,mask,denom,note):
        audit.rate('D',name,mask,int(denom.sum()),note)
        for seq in d.loc[mask,'SEQN']:events.append(dict(SEQN=int(seq),issue=name,action='retained; inspect flag',note=note))
    for f in FILES:
        for c,spec in books[f].items():
            if c=='SEQN' or c not in d:continue
                                                                                    
                                                                             
            if f=='DEMO_L' and c not in ['RIDAGEYR','RIAGENDR','INDFMPIR','WTMEC2YR','WTINT2YR','SDMVSTRA','SDMVPSU','RIDSTATR']:continue
            scope=eligibility(d,f,c); raw=basic_status(d[c],spec); reason=raw.copy()
            blank=missing_mask(d[c]); present=d['in_'+f]
            reason.loc[~scope.eq('in_scope')]=scope.loc[~scope.eq('in_scope')]
            reason.loc[scope.eq('in_scope')&~present]='no_component_record'
            reason.loc[scope.eq('in_scope')&present&blank]='unexplained_blank'
            if f=='BMX_L':
                comment_to_measure={'BMIWT':'BMXWT','BMIRECUM':'BMXRECUM','BMIHEAD':'BMXHEAD','BMIHT':'BMXHT',
                                    'BMILEG':'BMXLEG','BMIARML':'BMXARML','BMIARMC':'BMXARMC','BMIWAIST':'BMXWAIST','BMIHIP':'BMXHIP'}
                if c in comment_to_measure:
                    reason.loc[scope.eq('in_scope')&present&blank]='blank_comment_field'
                elif c!='BMDSTATS':
                    reason.loc[scope.eq('in_scope')&present&blank&d.BMDSTATS.eq(4)]='no_body_measures_exam_data'
                    paired=next((k for k,v in comment_to_measure.items() if v==c),None)
                    if paired:
                        reason.loc[scope.eq('in_scope')&present&blank&d[paired].eq(1)]='documented_could_not_obtain'
            if f=='BMX_L' and c=='BMXBMI':
                                                                                
                                                                              
                                                                               
                dependency=bmi_missing_dependency(d)
                bmi_blank=scope.eq('in_scope') & present & blank & d.BMDSTATS.ne(4)
                reason.loc[bmi_blank & dependency.ne('inputs_present')]=dependency.loc[bmi_blank & dependency.ne('inputs_present')]
                                                                             
                audit.rate('D','BMXBMI_missing_despite_both_inputs_present',
                           bmi_blank & dependency.eq('inputs_present'),int(bmi_blank.sum()),
                           'check unexpected missing BMI with both released weight and height')
            if f=='BMX_L' and c=='BMDBMIC':
                                                                             
                                                                        
                dep=bmi_category_missing_dependency(d)
                cat_blank=scope.eq('in_scope') & present & blank & d.BMDSTATS.ne(4)
                reason.loc[cat_blank & dep.ne('undetermined')]=dep.loc[cat_blank & dep.ne('undetermined')]
            if c in CLOCKS:
                sld='SLD012' if c in ['SLQ300','SLQ310'] else 'SLD013'
                reason.loc[scope.eq('in_scope')&present&blank&d[sld].isin([2,14])]='blank_compatible_with_CDC_disclosure_rule'
                                                                           
                                                                             
            audit.check('D',f+'_'+c+'_reason_partition',
                        len(reason)==len(d) and reason.notna().all() and reason.astype(str).str.len().gt(0).all(),
                        len(reason),f'{len(d)} classified source/person states')
            for group,mask in [('all_DEMO',pd.Series(True,index=d.index)),('adults18',d.RIDAGEYR.ge(18)),('in_scope',scope.eq('in_scope'))]:
                n=int(mask.sum())
                counts=reason.loc[mask].value_counts(dropna=False)
                audit.check('D',f+'_'+c+'_'+group+'_reconciliation',int(counts.sum())==n,
                            int(counts.sum()),n)
                for k,count in counts.items():
                    quality.append(dict(file=f,variable=c,universe=group,state=k,n=int(count),denominator=n,
                                        percent=100*count/n if n else None,denominator_definition=group+' unweighted records',
                                        status='WARN' if k in ['unexplained_blank','no_component_record','invalid','refused','dont_know','routing_unknown','age_scope_uncertain','possible_age20_at_exam_screening19',
                                        'bmi_uncomputable_height_absent','bmi_uncomputable_weight_absent',
                                        'bmi_uncomputable_weight_and_height_absent',
                                        'pediatric_category_unavailable_bmi_absent'] else 'PASS'))
            for state_name in ['unexplained_blank','no_component_record','invalid','refused','dont_know',
                               'routing_unknown','age_scope_uncertain','possible_age20_at_exam_screening19',
                               'bmi_uncomputable_height_absent','bmi_uncomputable_weight_absent',
                               'bmi_uncomputable_weight_and_height_absent',
                               'pediatric_category_unavailable_bmi_absent']:
                selected=scope.isin(['in_scope','routing_unknown','age_scope_uncertain'])
                audit.rate('D',f+'_'+c+'_'+state_name,selected&reason.eq(state_name),int(selected.sum()),
                           'unweighted applicable/uncertain-scope records; state retained and logged')
                                                                                        
            for idx in d.index[reason.ne('valid')]:
                detail.append(dict(SEQN=int(d.at[idx,'SEQN']),file=f,variable=c,state=reason.at[idx],scope=scope.at[idx],raw_state=raw.at[idx]))
            outside=~scope.isin(['in_scope','routing_unknown','age_scope_uncertain']) & ~blank
            flag(f+'_'+c+'_value_outside_nominal_scope',outside,pd.Series(True,index=d.index),'scope/routing inference only; verify before any exclusion')
    adults=d.adult18
    domains={'RIDAGEYR':d.RIDAGEYR.between(0,80)&d.RIDAGEYR.mod(1).eq(0),
             'RIAGENDR':d.RIAGENDR.isin([1,2]),
             'INDFMPIR':d.INDFMPIR.between(0,5)|d.INDFMPIR.isna()}
    for c in ['SLD012','SLD013']:
        domains[c]=d[c].isna()|d[c].isin([2,14])|(d[c].between(3,13.5)&d[c].mul(2).mod(1).eq(0))
    for c,valid in domains.items():audit.check('D',c+'_semantic_domain',valid.all(),int((~valid).sum()),0)
    for tag,sld in [('work','SLD012'),('free','SLD013')]:
        flag(tag+'_duration_interval_censored',adults & d[sld].isin([2,14]),adults,'CDC interval code; no exact duration imputation in main variables')
        any_clock=d[('SLQ300' if tag=='work' else 'SLQ320')+'_minutes'].notna() | d[('SLQ310' if tag=='work' else 'SLQ330')+'_minutes'].notna()
        flag(tag+'_censored_summary_with_released_clock',d[sld].isin([2,14])&any_clock,d.in_SLQ_L,
             'CDC describes clock suppression for extremes; boundary 14h clocks may remain; preserve and report')
        complete=d[tag+'_duration_clock_h'].notna()&d[sld].isin([2,14])
        outside_bounds=(d[sld].eq(2)&d[tag+'_duration_clock_h'].ge(3)) | (d[sld].eq(14)&d[tag+'_duration_clock_h'].lt(14))
        flag(tag+'_censored_interval_clock_conflict',complete&outside_bounds,complete,'check literal CDC interval against clock duration; no overwrite')
        pair=d[tag+'_duration_disagreement_h'].notna()
        flag(tag+'_CDC_rounding_difference_over_quarter_hour',pair & d[tag+'_duration_disagreement_h'].abs().gt(.250001),pair,'compare exact clocks with released half-hour summary; retained')
        flag(tag+'_equal_sleep_wake',adults & d[tag+'_equal_endpoints'],adults,'0h vs 24h ambiguous; main clock sample flagged false, alternative scenarios retained')
        flag(tag+'_clock_duration_extreme',adults & d[tag+'_duration_clock_extreme'],adults,'project sensitivity rule <3 or >=14; no deletion from master')
    flag('midpoint_antipodal_12h',adults & d.midpoint_antipodal,adults,'signed direction undefined at 12h; stored -12 by convention')
    for c in CLOCKS:
        flag(c+'_invalid_clock',d[c+'_parse_status'].eq('invalid'),d['in_SLQ_L'],'syntax/range failure; raw retained, derived clock missing')
        max_minute=1425 if c in ['SLQ300','SLQ320'] else 1410
        flag(c+'_beyond_codebook_clock_max',d[c+'_minutes'].gt(max_minute),d[c+'_minutes'].notna(),'codebook instruction maximum; retain and inspect if found')
        flag(c+'_non_quarter_hour',d[c+'_minutes'].notna() & d[c+'_minutes'].mod(15).ne(0),d[c+'_minutes'].notna(),'not assumed impossible; retained')
    flag('PHQ_DPQ100_answer_without_symptom',d[PHQ].eq(0).all(axis=1)&d.DPQ100.notna(),d.in_DPQ_L,'follow-up nominal skip inconsistency; not part of PHQ-9 score')
    flag('PHQ_DPQ100_missing_with_symptom',d[PHQ].isin([1,2,3]).any(axis=1)&d.DPQ100.isna(),d.in_DPQ_L,'follow-up missing; no effect on symptom-sum eligibility')
    for c,bound in [('RIDAGEYR',80),('INDFMPIR',5),('OCQ180',80)]:
        flag(c+'_public_topcode',d[c].eq(bound),d[c].notna(),'public topcode/range endpoint; preserve, not an outlier correction')
    flag('OCQ180_public_bottomcode',d.OCQ180.eq(5),d.OCQ180.notna(),'1-5 hours interval')
    bmi=d.BMXBMI.notna()&d.BMXWT.notna()&d.BMXHT.gt(0)
    flag('BMI_rounding_disagreement',bmi&(d.BMXBMI-d.BMXWT/(d.BMXHT/100)**2).abs().gt(.15),bmi,'check only; do not overwrite released BMI')
    flag('BMI_extreme_adult',adults&d.BMXBMI.notna()&~d.BMXBMI.between(10,70),adults&d.BMXBMI.notna(),'project plausibility screen, not CDC hard validity limits')
    write_csv(report/'merged_quality.csv',quality)
    write_csv(report/'missingness_reasons_by_person.csv',detail)
    pd.DataFrame(events,columns=['SEQN','issue','action','note']).to_csv(report/'flagged_records.csv',index=False,encoding='utf-8-sig')


def weight_state_masks(s):
    """Mutually exclusive, exhaustive weight categories (including infinities)."""
    finite=np.isfinite(s)
    return [('missing',s.isna()),('zero',s.eq(0)),
            ('positive',s.gt(0)&finite),('negative',s.lt(0)&finite),
            ('nonfinite_nonmissing',~finite&s.notna())]


def audit_sample(d,report,audit):
    """F01-F08: auditable sequential flow, separate samples, survey design.

    Descriptive cell counts are NOT a survey-weighted estimate or variance
    calculation. Preserve the full base for future design-based domain analyses.
    """
    steps=[('DEMO base',pd.Series(True,index=d.index,dtype=bool)),
           ('age 18+',d.adult18),
           ('valid age and recorded sex',d.demographic_valid),
           ('positive MEC weight',d.mec_weight_positive),
           ('valid survey design',d.design_valid),
           ('nine valid PHQ items',d.phq9.notna()),
           ('four valid clocks',d.clock_complete),
           ('distinct sleep/wake endpoints',d.clock_unambiguous)]
    flow=[];current=pd.Series(True,index=d.index,dtype=bool)
    for name,mask in steps:
        before=int(current.sum());current &= mask;n=int(current.sum());excluded=before-n
        flow.append(dict(step=name,enter_n=before,excluded_n=excluded,remaining_n=n,
                         denominator=before,excluded_percent=100*excluded/before if before else None,status='PASS'))
    audit.check('F','sample_flow_matches_main',current.equals(d.sample_main),
                int(current.sum()),int(d.sample_main.sum()))
    audit.check('F','sample_flow_partition',
                all(r['enter_n']==r['excluded_n']+r['remaining_n'] for r in flow) and
                flow[-1]['remaining_n']==int(d.sample_main.sum()),
                'sequential exclusions and survivors','exact partition at every stage')
    audit.check('F','age_scope_18_plus',d.adult18.equals(d.RIDAGEYR.between(18,80)),
                'inclusive screen age (80 means 80+)','age >=18, public topcode 80')

                                                                             
    excluded_extreme=d.work_duration_clock_extreme|d.free_duration_clock_extreme
    audit.check('F','separate_sleep_sensitivity_flags',
                d.sample_sensitivity_no_clock_extremes.equals(d.sample_main & ~excluded_extreme) and
                d.sample_sensitivity_nonantipodal.equals(d.sample_main & ~d.midpoint_antipodal) and
                d.sample_sensitivity_typical_sleep.equals(d.sample_main & ~excluded_extreme & ~d.midpoint_antipodal),
                'three separately labeled flags','exact logical definitions')

                                                                             
    bmi=d['BMXBMI']; bmi_base=(d.adult18 & d.mec_weight_positive &
                               d.design_valid & d.in_BMX_L & bmi.gt(0) & np.isfinite(bmi))
    audit.check('F','auxiliary_bmi_independent_scope',
                d.sample_auxiliary_bmi_adult.equals(bmi_base) and
                d.sample_auxiliary_bmi_overlap_main.equals(bmi_base & d.sample_main),
                'adult BMI and PHQ/sleep overlap flags','not a main-sample requirement')
    audit.check('F','separate_sample_subset_invariants',
                all((~d[c] | d.sample_main).all() for c in
                    ['sample_main_no_sleep8','sample_sensitivity_income',
                     'sample_sensitivity_employment_known','sample_sensitivity_employed',
                     'sample_sensitivity_no_clock_extremes','sample_sensitivity_nonantipodal',
                     'sample_sensitivity_typical_sleep','sample_auxiliary_bmi_overlap_main']) and
                (~d.sample_sensitivity_employed | d.sample_sensitivity_employment_known).all(),
                'subset relations','all declared main-sample sensitivity flags are subsets')
    counts=[]
    for c in [c for c in d if c.startswith('sample_')]:
        n=int(d[c].sum());den=int(d.adult18.sum())
        counts.append(dict(sample=c,n=n,denominator=den,percent=100*n/den if den else None,
                           status='PASS',note='nonexclusive flags; all base records remain'))

    weight=[]
    for group,mask in [('DEMO',pd.Series(True,index=d.index,dtype=bool)),
                       ('adult18',d.adult18),('main',d.sample_main)]:
        for c in ['WTMEC2YR','WTINT2YR']:
            s=d.loc[mask,c]
            states=weight_state_masks(s)
            for label,condition in states:
                weight.append(dict(universe=group,variable=c,state=label,n=int(condition.sum()),
                    denominator=len(s),percent=100*condition.sum()/len(s) if len(s) else None,
                    status='FAIL' if label in ('negative','nonfinite_nonmissing') and condition.any() else 'PASS'))
            audit.check('F',group+'_'+c+'_weight_categories_partition',
                sum(int(condition.sum()) for _,condition in states)==len(s),
                'mutually exclusive category sum','total records in universe')
    audit.check('F','no_negative_or_infinite_weights',all(r['status']!='FAIL' for r in weight),
                'see weight_states.csv','no negative/nonfinite weights')
    audit.check('F','weight_exam_consistency',
                d.loc[d.RIDSTATR.eq(1),'WTMEC2YR'].eq(0).all() and
                d.loc[d.RIDSTATR.eq(2),'WTMEC2YR'].gt(0).all(),
                'interview-only zero; examined positive','interview-only zero; examined positive')
    audit.check('F','interview_weight_positive',
                (d.WTINT2YR.gt(0)&np.isfinite(d.WTINT2YR)).all(),
                'all interview respondents','finite positive WTINT2YR')
    audit.check('F','main_positive_weight_and_valid_design',
                d.loc[d.sample_main,'mec_weight_positive'].all() and
                d.loc[d.sample_main,'design_valid'].all(),int(d.sample_main.sum()),'all main')
    audit.check('F','all_design_fields_valid',d.design_valid.all(),
                int((~d.design_valid).sum()),0)

                                                                        
    design=[]; psu_cells=[]; design_summary=[]
    universes=[('DEMO',pd.Series(True,index=d.index,dtype=bool)),
               ('adult18',d.adult18),
               ('MEC_positive',d.mec_weight_positive),
               ('main',d.sample_main),
               ('bmi_adult',d.sample_auxiliary_bmi_adult)]
    for group,mask in universes:
        subset=d.loc[mask]; prior_cells=len(psu_cells); singles=0
        for stratum,g in subset.groupby('SDMVSTRA',dropna=False):
            psus=sorted(g.SDMVPSU.dropna().unique().tolist());npsu=len(psus)
            singles+=int(npsu<2)
            design.append(dict(universe=group,stratum=stratum,n=len(g),
                psu_values=str(psus),n_psu=npsu,
                status='WARN' if npsu<2 else 'PASS'))
            for psu,gg in g.groupby('SDMVPSU',dropna=False):
                psu_cells.append(dict(universe=group,stratum=stratum,psu=psu,
                    n=len(gg),positive_mec_weight_n=int(gg.WTMEC2YR.gt(0).sum())))
        actual_cells=psu_cells[prior_cells:]
        n_cells=len(actual_cells);n_strata=sum(r['universe']==group for r in design)
        audit.check('F',group+'_design_cell_partition',
            sum(r['n'] for r in actual_cells)==len(subset) and
            sum(r['n'] for r in design if r['universe']==group)==len(subset),
            'stratum and nested PSU cell totals','universe row count')
        design_summary.append(dict(universe=group,n=len(subset),n_strata=n_strata,
            n_stratum_psu_cells=n_cells,n_strata_with_fewer_than_two_psus=singles,
            positive_mec_weight_n=int(subset.mec_weight_positive.sum()),
            note='descriptive coverage; not variance estimation'))
    audit.rate('F','main_strata_with_one_PSU',
               pd.Series([r['n_psu']<2 for r in design if r['universe']=='main']),
               sum(r['universe']=='main' for r in design),
               'diagnostic only; later domain analysis retains full design')
    for name,rows in [('sample_flow',flow),('sample_counts',counts),
                      ('weight_states',weight),('survey_design_cells',design),
                      ('survey_design_psu_cells',psu_cells),
                      ('survey_design_summary',design_summary)]:
        write_csv(report/(name+'.csv'),rows)
                                                                      
    reasons=pd.DataFrame({'SEQN':d.SEQN.astype('int64')})
    for name,mask in steps[1:]: reasons['fails_'+name.replace(' ','_')]=~mask
    reasons.to_csv(report/'sample_exclusion_flags.csv',index=False,encoding='utf-8-sig')


def run(root,run_id=None):
    root=Path(root).resolve();run_id=run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    if Path(run_id).name!=run_id or run_id in ['.','..']:raise ValueError('run-id must be a single directory name')
    report=root/'reports/phase1/preparation'/run_id
    report.mkdir(parents=True,exist_ok=False);audit=Audit(report)
    processed=root/'data/processed'/run_id
    try:
        env=capture_environment(root,run_id,command=sys.argv)
        write_json(report/'environment.json',env)
        inputs_before={f:sha(root/'data/raw'/f'{f}.xpt') for f in FILES}
        data,books=load_inputs(root,report,audit)
        base=merge_inputs(data,report,audit)
        d=add_sample_flags(derive_variables(base))
        audit_quality(d,books,report,audit);audit_sample(d,report,audit)
                                                                           
                                                                           
                                                                           
        reduced=base.copy()
        for auxiliary in ('OCQ_L','BMX_L'):
            for column in data[auxiliary].columns:
                if column != 'SEQN':
                    reduced[column]=np.nan
            reduced['in_'+auxiliary]=False
        reduced_flags=add_sample_flags(derive_variables(reduced))
        primary=('sample_main','phq9','work_duration_clock_h',
                 'free_duration_clock_h','duration_diff_clock_h',
                 'midpoint_diff_signed_h')
        differing=[column for column in primary
                   if not d[column].equals(reduced_flags[column])]
        audit.check('C','auxiliary_values_do_not_gate_main',not differing,
                    differing or 'all primary outcome/predictor/eligibility values unchanged',
                    'no differences when all auxiliary values and presence flags are suppressed')
        for c,mask in [('phq9',d.phq9.notna()),('phq_no_sleep8',d.phq_no_sleep8.notna())]:
            limit=27 if c=='phq9' else 24
            audit.check('E',c+'_score_bounds',d.loc[mask,c].between(0,limit).all(),f'n={mask.sum()}',f'[0,{limit}]')
        audit.check('E','midpoint_signed_range',d.midpoint_diff_signed_h.dropna().ge(-12).all() and d.midpoint_diff_signed_h.dropna().lt(12).all(),'computed','[-12,12)')
        audit.check('E','onset_signed_range',d.onset_diff_signed_h.dropna().ge(-12).all() and d.onset_diff_signed_h.dropna().lt(12).all(),'computed','[-12,12)')
                                                                             
                                                                           
        for check in validate_derived_outputs(d):
            audit.check('E',check['name'],check['ok'],
                        f"mismatch={check['mismatch_n']}; n={check['n_tested']}",
                        'zero discrepancies against independently calculated reference')
        audit.check('A','raw_hashes_after',inputs_before=={f:sha(root/'data/raw'/f'{f}.xpt') for f in FILES},'before/after hashes','identical')
        processed.mkdir(parents=True,exist_ok=False)
        d.SEQN=d.SEQN.astype('int64')
        master=processed/'nhanes_prepared_all.csv.gz';adults=processed/'nhanes_prepared_adult18.csv.gz'
                                                                                 
        d.to_csv(master,index=False,encoding='utf-8',na_rep='NA',float_format='%.17g',compression={'method':'gzip','mtime':0})
        d.loc[d.adult18].to_csv(adults,index=False,encoding='utf-8',na_rep='NA',float_format='%.17g',compression={'method':'gzip','mtime':0})
                                                                                         
        reread=pd.read_csv(master,float_precision='round_trip',keep_default_na=False,na_values=['NA'])
        audit.check('A','prepared_roundtrip_shape',reread.shape==d.shape,reread.shape,d.shape)
        for c in ['SEQN','WTMEC2YR','WTINT2YR','SDMVSTRA','SDMVPSU','phq9','phq_no_sleep8']:
            audit.check('A','prepared_roundtrip_'+c,np.array_equal(reread[c].to_numpy(),d[c].to_numpy(),equal_nan=True),'roundtrip','exact values incl zero/missing')
        write_csv(report/'prepared_columns.csv',[dict(variable=c,dtype=str(d[c].dtype),origin='raw' if c in base and not c.startswith('in_') else 'derived_or_flag') for c in d])
        artifacts=[]
        for p in [master,adults]:artifacts.append(dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p)))
        status=Counter(r['status'] for r in audit.rows)
        summary=dict(status='PASS_WITH_WARNINGS' if status['WARN'] else 'PASS',checks=dict(status),
                     rows_all=len(d),rows_adult18=int(d.adult18.sum()),sample_main=int(d.sample_main.sum()),
                     raw_files_modified=False,prepared=artifacts,report=str(report.relative_to(root)),
                     limitations=['Windows/Python 3.13 execution must be verified on Windows; actual environment recorded',
                                  'Pandas read_sas diagnostic can misdecode real zero: not used as data source',
                                  'Blank reasons beyond documented age/MEC/skip/disclosure rules remain unknown',
                                  'Prepared sample flags do not implement survey variance estimation or remove item nonresponse bias'])
        write_json(report/'summary.json',summary)
        write_csv(report/'checks.csv',audit.rows)
        write_json(report/'report_artifacts.json',record_report_artifacts(root,report))
        write_json(root/'reports/phase1/preparation/latest.json',dict(run_id=run_id,report=str(report.relative_to(root)),processed=str(processed.relative_to(root))))
        print(json.dumps(summary,indent=2));return 0
    except Exception:
        (report/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if not any(r['status']=='FAIL' for r in audit.rows):
            audit.rows.append(dict(area='runtime',control='uncaught_exception',status='FAIL',actual=traceback.format_exc(),expected='complete run'))
        write_csv(report/'checks.csv',audit.rows)
        write_json(report/'summary.json',dict(status='FAIL',checks=dict(Counter(r['status'] for r in audit.rows)),report=str(report.relative_to(root))))
        traceback.print_exc();return 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--run-id')
    a=p.parse_args();sys.exit(run(a.root,a.run_id))
