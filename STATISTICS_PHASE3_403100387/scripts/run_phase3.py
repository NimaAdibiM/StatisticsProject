"""One reproducible run. The data root and the project are never written to."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import zipfile
from datetime import datetime,timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONUTF8'] = '1'
os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT),str(ROOT/'src')])
RETURN = 'SEND_PHASE3_WINDOWS_OUTPUTS_TO_CHATGPT.zip'


def checksum(f):
    with open(f,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,record):
    path.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def finish(out):
    manifest = {f.relative_to(out).as_posix():checksum(f) for f in sorted(out.rglob('*'))
                if f.is_file() and f.name not in ('manifest.json',RETURN)}
    write(out/'manifest.json',manifest)
    with zipfile.ZipFile(out/RETURN,'x',zipfile.ZIP_DEFLATED) as z:
        for name in list(manifest)+['manifest.json']:
            z.write(out/name,name)
    with zipfile.ZipFile(out/RETURN) as z:
        if z.testzip() is not None:
            raise OSError('ZIP validation failed')


def inputs(data,master):
    paths = [master]+[data/'raw'/(k+'_L.xpt') for k in ('BMX','DEMO','DPQ','OCQ','SLQ')]
    return {p.name:checksum(p) for p in paths}


def sources():
    files = [ROOT/'requirements.txt']
    for name in ('config','scripts','src/phase3','tests','stage1'):
        files.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return {p.relative_to(ROOT).as_posix():checksum(p) for p in sorted(files)}


def test_suite(rel,out,master,number):
    env = dict(os.environ,PHASE3_TEST_INPUT=str(master))
    label = 'stage1_tests' if 'stage1' in rel else 'method_tests'
    proc = subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/rel),'-v'],
                          cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8')
    (out/(label+'.log')).write_text(proc.stdout,encoding='utf8')
    if proc.returncode or f'Ran {number} tests' not in proc.stdout or not proc.stdout.strip().endswith('OK'):
        raise RuntimeError('Test gate failed: '+label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path,default=ROOT/'runs')
    parser.add_argument('--workers',type=int,default=min(5,os.cpu_count() or 1))
    args = parser.parse_args()
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    out = args.output.resolve()/stamp
    out.mkdir(parents=True,exist_ok=False)
    receipt = dict(run_id=stamp,platform=platform.platform(),python=platform.python_version(),
                   workers=args.workers,status='FAIL',r_survey='NOT_RUN',rscript_detected=bool(shutil.which('Rscript')),
                   windows_native='NOT_RUN',report='separate candidate; review required')
    def log(msg):
        text = f'{datetime.now(timezone.utc).isoformat()} {msg}'
        print(text,flush=True)
        with (out/'run.log').open('a',encoding='utf8') as f:
            print(text,file=f)
    try:
        log('Begin isolated run '+stamp)
        if sys.flags.optimize:
            raise RuntimeError('Run without -O: assertions are part of the independent reference.')
        if sys.version_info[:2] not in [(3,12),(3,13)]:
            raise RuntimeError('Requires Python 3.12 or 3.13')
        if not 1<=args.workers<=32:
            raise ValueError('workers must be between 1 and 32')
        deps = dict(line.split('==') for line in (ROOT/'requirements.txt').read_text().splitlines() if line)
        receipt['packages'] = {k:version(k) for k in deps}
        if receipt['packages']!=deps:
            raise RuntimeError('Install pinned requirements.txt')
        from stage1.validate_input import run
        from phase3.common import dataset,MASTER,CFG,require,utc,save
        from phase3.survey import Design,inference,sensitivities
        from phase3.response import diagnose
        from phase3.resampling import simulate,bootstrap
        from phase3.plots import figures
        from phase3.acceptance import matrix
        from tests.reference import audit
        from tests.pilot_diagnostic import compare
        from threadpoolctl import threadpool_info
        import pandas as pd
        data = args.data.resolve()
        master = data/MASTER
        before = inputs(data,master)
        code = sources()
        write(out/'source_sha256.json',code)
        write(out/'input_sha256.json',before)
        write(out/'runtime.json',[{k:v for k,v in lib.items() if k!='filepath'} for lib in threadpool_info()])
        receipt.update(srs_seed=CFG['srs_seed'],rao_wu_seed=CFG['rao_wu_seed'],replicates=CFG['replicates'])
        gate = run(master,out/'input_validation.json',data/'raw')
        require(gate['status']=='PASS' and gate['raw_files_checked']==5,'Gate 0 input mismatch')
        test_suite('stage1/tests',out,master,11)
        log('Gate 0: SHA, 5 XPT, master, identity, phase 2 and 11 input tests passed')
        d = dataset(master)
        design = Design(d.strata,d.psu,d.w.to_numpy())
        model,w2,diag = diagnose(d,out)
        lock = json.loads((out/'model_lock.json').read_text(encoding='utf8'))
        receipt.update(ipw_lock=lock['timestamp'],ipw_config=lock['config_sha256'],
                       ipw_support=diag['status'],ipw_interpretation='diagnostic only')
        log('IPW locked and checked. Support review: '+str(diag['lost_categories'])+'; alerts '+str(diag['alerts']))
        require(not diag['alerts'] and diag['lost_categories']==['job_unknown'],'Unexpected diagnostics; review before effects')
        test_suite('tests',out,master,23)
        log('23 method tests passed; primary outcome calculation starts')
        receipt['outcome_start'] = utc()
        main_table = inference(d,design,out)
        simulate(d,out)
        log('Taylor, KG, tests, four groups and SRS done')
        bootstrap(d,design,main_table,model,w2,diag,out,args.workers,log)
        sensitivities(d,design,out)
        compare(d,out)
        log('Independent reconstruction and numerical comparison from XPT')
        checked = audit(out,data/'raw',master,CFG)
        write(out/'oracle_receipt.json',checked)
        figures(d,out)
        require(inputs(data,master)==before and sources()==code,'Input or code changed')
        matrix(out)
        receipt.update(unchanged=True,reference=checked,unit_tests=34,status='PASS',
                       windows_native='EXECUTED_REVIEW_REQUIRED' if os.name=='nt' else 'NOT_RUN')
        log('Computation complete. IPW support warning retained. Report review is separate.')
    except Exception as exc:
        receipt.update(error=str(exc),status='FAIL')
        log(traceback.format_exc())
    finally:
        receipt['seconds'] = round(time.monotonic()-start,3)
        receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write(out/'receipt.json',receipt)
        finish(out)
        print(out/RETURN,flush=True)
    return 0 if receipt['status']=='PASS' else 1


if __name__=='__main__':
    sys.exit(main())
