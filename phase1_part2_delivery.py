from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from phase1_describe import (FIGURE_NAMES, TABLE_NAMES, compute_run, project_path, sha256, write_json)
from phase1_part2_verify import validate_run, verify_fingerprints, verify_manifest


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outcomes = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes.append(dict(test=test.id(), outcome='PASS'))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes.append(dict(test=test.id(), outcome='FAIL'))

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes.append(dict(test=test.id(), outcome='ERROR'))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes.append(dict(test=test.id(), outcome='SKIP', reason=reason))


def test_summary(result):
    return dict(tests_run=result.testsRun, passed=sum(x['outcome'] == 'PASS' for x in result.outcomes),
                failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                status='PASS' if result.wasSuccessful() and not result.skipped else 'FAIL_OR_INCOMPLETE',
                outcomes=result.outcomes)


def run_new_tests(root, report):
    stream = io.StringIO()
    with patch.dict(os.environ, {'NHANES_PART2_TEST_RUN_ID': report.name}):
        suite = unittest.defaultTestLoader.discover(str(root / 'tests'), pattern='test_phase1_describe*.py')
        result = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=RecordingResult).run(suite)
    (report / 'tests.txt').write_text(stream.getvalue(), encoding='utf-8')
    summary = test_summary(result)
    write_json(report / 'tests.json', summary)
    return summary


def run_legacy_tests(root, report):
    code = r'''import io,json,pathlib,sys,unittest
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'src'))
sys.path.insert(0,str(root/'scripts'))
sys.path.insert(0,str(root/'tests'))
class Result(unittest.TextTestResult):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.outcomes=[]
    def addSuccess(self,t):
        super().addSuccess(t);self.outcomes.append([t.id(),'PASS'])
    def addFailure(self,t,e):
        super().addFailure(t,e);self.outcomes.append([t.id(),'FAIL'])
    def addError(self,t,e):
        super().addError(t,e);self.outcomes.append([t.id(),'ERROR'])
    def addSkip(self,t,r):
        super().addSkip(t,r);self.outcomes.append([t.id(),'SKIP',r])
suite=unittest.TestSuite()
for path in sorted((root/'tests').glob('test_*.py')):
    if not path.name.startswith('test_phase1_describe'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(path.stem))
stream=io.StringIO()
result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Result).run(suite)
report=pathlib.Path(sys.argv[2])
(report/'legacy_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
blockers=[]
unexpected=[]
for test,detail in result.errors:
    missing_readstat="ModuleNotFoundError: No module named 'pyreadstat'" in detail
    normalized=detail.replace(chr(92),'/')
    known_missing_input=('FileNotFoundError:' in detail or 'requires raw data file:' in detail) and any(fragment in normalized for fragment in ('/data/raw', '/data/processed/delivery_20261103', '/reports/phase1/preparation/delivery_20261103'))
    item=dict(test=test.id(),reason=detail.splitlines()[-1])
    (blockers if missing_readstat or known_missing_input else unexpected).append(item)
known_historical_skips=[dict(test=t.id(),reason=r) for t,r in result.skipped if r.strip() == 'Archive of original Work release not present']
unexpected_skips=[dict(test=t.id(),reason=r) for t,r in result.skipped if r.strip() != 'Archive of original Work release not present']
summary=dict(environment_blockers=blockers,unexpected_errors=unexpected,known_historical_skips=known_historical_skips,unexpected_skips=unexpected_skips,tests_run=result.testsRun,passed=sum(x[1]=='PASS' for x in result.outcomes),failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),outcomes=result.outcomes,status='PASS' if result.wasSuccessful() and not result.skipped else 'FAIL_OR_INCOMPLETE',note='Full unchanged legacy suite attempted. Raw XPT and an older Work-release snapshot can be absent from a Part 2 transfer. Historical blockers are not counted as passing tests.')
(report/'legacy_tests.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
'''
    process = subprocess.run([sys.executable, '-c', code, str(root), str(report)], cwd=root, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (report / 'legacy_process.txt').write_text(process.stdout + process.stderr, encoding='utf-8')
    if process.returncode or not (report / 'legacy_tests.json').is_file():
        raise RuntimeError('Could not document attempted legacy suite')
    return json.loads((report / 'legacy_tests.json').read_text(encoding='utf-8'))


def check_legacy_limitations(legacy, require_complete=False):
    if legacy.get('tests_run', 1) <= 0 or legacy.get('passed', 1) <= 0:
        raise RuntimeError('No legacy tests successfully executed; export blocked.')
    if require_complete and (legacy.get('status') != 'PASS' or legacy.get('errors', 0) or legacy.get('failures', 0) or legacy.get('skipped', 0) or legacy.get('passed', 0) != legacy.get('tests_run', -1)):
        raise RuntimeError('Windows requires complete PASS of legacy tests; export blocked.')
    if legacy.get('failures', 0) or legacy.get('unexpected_errors') or legacy.get('unexpected_skips'):
        raise RuntimeError('Unexpected legacy failure; see legacy_tests.txt. Export blocked.')
    if legacy.get('errors', 0) != len(legacy.get('environment_blockers', [])):
        raise RuntimeError('Undocumented legacy errors; export blocked')
    if legacy.get('skipped', 0) != len(legacy.get('known_historical_skips', [])) + len(legacy.get('unexpected_skips', [])):
        raise RuntimeError('Undocumented legacy skips; export blocked')


def ensure_exportable(root, report, run_id):
    status = json.loads((report / 'run_status.json').read_text(encoding='utf-8'))
    tests = json.loads((report / 'tests.json').read_text(encoding='utf-8'))
    validation = json.loads((report / 'validation.json').read_text(encoding='utf-8'))
    if status.get('status') not in ('SUCCESS', 'REVIEW_ONLY') or status.get('run_id') != run_id:
        raise RuntimeError('Current run is neither completed nor reviewable')
    if status.get('status') == 'SUCCESS' and not (
            status.get('h02_status') == 'EXECUTED_ON_WINDOWS_PYTHON313' and
            status.get('h06_status') == 'PASS' and
            status.get('windows_python313_verified') is True and
            status.get('legacy_full_success_claimed') is True):
        raise RuntimeError('Unverified H02/H06 cannot produce SUCCESS')
    if tests.get('status') != 'PASS' or tests.get('tests_run', 0) <= 0 or any(tests.get(k, 0) for k in ('failures', 'errors', 'skipped')):
        raise RuntimeError('New tests failed or incomplete')
    if validation.get('status') != 'PASS' or validation.get('run_id') != run_id:
        raise RuntimeError('Independent validation failed')
    legacy_path = report / 'legacy_tests.json'
    if status.get('windows_python313_verified'):
        if not legacy_path.is_file():
            raise RuntimeError('Missing documented legacy test results on Windows')
        legacy = json.loads(legacy_path.read_text(encoding='utf-8'))
        check_legacy_limitations(legacy, require_complete=False)
        if status.get('legacy_tests') != legacy.get('status'):
            raise RuntimeError('Legacy test status mismatch')
        if status.get('legacy_full_success_claimed'):
            check_legacy_limitations(legacy, require_complete=True)
            if status.get('h06_status') != 'PASS':
                raise RuntimeError('Inconsistent H06 claim')
        elif (status.get('h06_status') != 'INCOMPLETE_DOCUMENTED' or
              legacy.get('status') == 'PASS' or
              not (legacy.get('environment_blockers') or legacy.get('known_historical_skips'))):
            raise RuntimeError('Incomplete historical suite not transparently documented')
    provenance = json.loads((report / 'provenance.json').read_text(encoding='utf-8'))
    verify_fingerprints(root, provenance)
    return status


def review_files(root, report, figures):
    provenance = json.loads((report / 'provenance.json').read_text(encoding='utf-8'))
    files = set()
    for folder in ('src', 'scripts', 'tests', 'docs'):
        files.update(p for p in (root / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    files.update(p for p in root.iterdir() if p.is_file() and p.suffix in ('.md', '.txt', '.cmd'))
    files.add(root / '.gitignore')
    files.update(p for p in (root / 'data').iterdir() if p.is_file())
    files.update(project_path(root, p) for p in provenance['input_hashes'])
    files.update(p for p in report.iterdir() if p.is_file())
    files.update(p for p in figures.iterdir() if p.is_file())
    return sorted(files)


def write_manifest(root, report, figures):
    files = [p for p in review_files(root, report, figures) if p.name != 'manifest.json']
    entries = [dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha256(p)) for p in files]
    current_status = json.loads((report / 'run_status.json').read_text(encoding='utf-8'))['status']
    write_json(report / 'manifest.json', dict(schema_version=1, run_id=report.name, status=current_status,
               scope='Review payload; manifest excludes itself. ZIP receipt hashes manifest.', files=entries))
    return files + [report / 'manifest.json']


def build_review_zip(root, report, figures, destination):
    ensure_exportable(root, report, report.name)
    verify_manifest(root, report)
    if destination.exists():
        raise FileExistsError('Archive exists: ' + str(destination))
    files = review_files(root, report, figures)
    run_status = json.loads((report / 'run_status.json').read_text(encoding='utf-8'))
    receipt = dict(package_kind='part2_review', run_id=report.name, status=run_status['status'],
                   status_scope='Part 2 descriptive analysis; full old test suite separately reported',
                   h02_status=run_status.get('h02_status'), h06_status=run_status.get('h06_status'),
                   legacy_tests=run_status.get('legacy_tests'),
                   manifest='StatisticsProject/' + (report / 'manifest.json').relative_to(root).as_posix(),
                   manifest_sha256=sha256(report / 'manifest.json'),
                   note='Current descriptive run only; accepted preparation pointer/summary are necessary input evidence. Historical detailed preparation reports omitted; full project retains them. No raw XPT or virtual environment.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
            for path in files:
                relative = path.relative_to(root)
                if '.venv' in relative.parts or 'raw' in relative.parts or path.suffix.lower() == '.xpt':
                    raise RuntimeError('Forbidden review payload: ' + str(relative))
                archive.write(path, 'StatisticsProject/' + relative.as_posix())
            archive.writestr('StatisticsProject/PART2_REVIEW_RECEIPT.json', json.dumps(receipt, indent=2) + '\n')
        with zipfile.ZipFile(destination) as archive:
            if archive.testzip() is not None:
                raise RuntimeError('ZIP CRC failure')
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


def write_inventory(root, report, figures):
    rows = []
    meanings = {
        'sample_counts.csv': ('Sample membership counts; nonexclusive rows', 'accepted flags'),
        'categorical_frequency.csv': ('Recorded sex and fixed age-group frequency/percent', 'adult18; sample_main'),
        'phq9_distribution.csv': ('Scores 0-27, zeros and empirical CDF', 'adult18; sample_main'),
        'numeric_summary.csv': ('Mean/median/SD/quantiles/IQR/min/max with units', 'adult18; main; sensitivity; independent BMI'),
        'grouped_summary.csv': ('Sleep and PHQ descriptions by age and recorded sex', 'sample_main'),
        'weighted_comparison.csv': ('Unweighted/WTMEC2YR summaries on identical people', 'sample_main; independent BMI'),
        'flag_frequency.csv': ('Existing extreme/censored-duration and antipodal flags', 'adult18; sample_main'),
        'missingness.csv': ('Missing count and denominator by variable', 'adult18; main; independent BMI'),
        'histogram_bins.csv': ('Every plotted histogram bin and denominator', 'sample_main'),
        'variable_dictionary.csv': ('Units, sources and scientific caveats', 'prepared variables'),
    }
    for name in (*TABLE_NAMES, *FIGURE_NAMES, 'interpretation_FA.md', 'methods.md', 'requirements_coverage.csv',
                 'requirements_coverage_FA.md', 'tests.txt', 'tests.json', 'legacy_tests.txt', 'legacy_tests.json',
                 'legacy_process.txt', 'validation.json', 'provenance.json', 'run_status.json', 'run.log'):
        path = figures / name if name in FIGURE_NAMES else report / name
        if not path.is_file():
            raise RuntimeError('Missing inventory output: ' + name)
        meaning, sample = meanings.get(name, ('Figure with labels/denominators' if name in FIGURE_NAMES else 'Documentation or execution evidence', 'sample_main' if name in FIGURE_NAMES else 'this run'))
        rows.append(dict(file=name, path=path.relative_to(root).as_posix(), meaning=meaning, sample_source=sample,
                         control_status='PASS' if name not in ('legacy_tests.txt', 'legacy_tests.json', 'legacy_process.txt') else 'SEE_LEGACY_STATUS'))
    import pandas as pd
    pd.DataFrame(rows).to_csv(report / 'output_inventory.csv', index=False, encoding='utf-8-sig')
    lines = ['# فهرست خروجی‌های اجرای واقعی', '', '| فایل | مسیر | معنا | نمونه | کنترل |', '|---|---|---|---|---|']
    lines.extend('| ' + ' | '.join(str(r[c]) for c in ('file', 'path', 'meaning', 'sample_source', 'control_status')) + ' |' for r in rows)
    lines += ['', 'اثر انگشت همه فایل‌های بسته در `manifest.json` است. خود manifest به‌دلیل خودارجاعی در فهرست خودش نیست؛ رسید ZIP اثر انگشت آن را دارد.',
              '`REVIEW_ONLY` یعنی خروجی توصیفی و آزمون‌های جدید برای ممیزی آماده‌اند، اما H02/H06 هنوز تأیید نهایی نشده‌اند. رسید `SUCCESS` تنها پس از تأیید هر دو صادر می‌شود.']
    (report / 'OUTPUT_INVENTORY_FA.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run-id')
    parser.add_argument('--legacy-only', action='store_true')
    parser.add_argument('--legacy-output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.legacy_only:
        if args.legacy_output is None:
            parser.error('--legacy-output required')
        args.legacy_output.mkdir(parents=True, exist_ok=False)
        run_legacy_tests(root, args.legacy_output)
        return 0
    run_id = None
    report = None
    archive_created = False
    destination = None
    started = datetime.now(timezone.utc).isoformat()
    try:
        run_id, report, figures = compute_run(root, args.run_id)
        log = [f'{started} START fresh part2 execution', f'Computed new tables/figures in {run_id}']
        tests = run_new_tests(root, report)
        log.append(f'New tests: {tests["status"]}, run={tests["tests_run"]}, passed={tests["passed"]}')
        if tests['status'] != 'PASS':
            raise RuntimeError('New tests failed; see tests.txt')
        legacy = run_legacy_tests(root, report)
        check_legacy_limitations(legacy, require_complete=False)
        log.append(f'Legacy suite attempted: {legacy["status"]}; passed={legacy["passed"]}; errors={legacy["errors"]}; failures={legacy["failures"]}; skipped={legacy["skipped"]}')
        validation = validate_run(root, run_id)
        write_json(report / 'validation.json', validation)
        warnings = ['No design-based SE/CI or item-nonresponse correction; descriptive selected-sample summaries only.',
                    'Windows/Python 3.13 double-click execution has not been run in this Work environment.']
        if legacy['status'] != 'PASS':
            warnings.append('Full legacy suite is not confirmed here; see unchanged-suite attempt in legacy_tests.json/txt. Raw XPT and archived snapshots are absent; native Windows paths and missing optional preparation packages can block legacy tests.')
        environment = json.loads((report / 'provenance.json').read_text(encoding='utf-8'))['environment']
        if sys.platform == 'win32' and not environment['windows_python313_verified']:
            raise RuntimeError('Windows review requires Python 3.13; this interpreter cannot verify H02.')
        if environment['windows_python313_verified']:
            warnings = [warning for warning in warnings if not warning.startswith('Windows/Python 3.13')]
        if tuple(int(x) for x in environment['packages']['pandas'].split('.')[:2]) < (2, 3):
            warnings.append('Work pandas is below requirements.txt minimum 2.3; actual version recorded. No dependency files changed. Windows target uses original dependencies.')
        h06_status = 'PASS' if legacy['status'] == 'PASS' else 'INCOMPLETE_DOCUMENTED'
        h02_status = 'EXECUTED_ON_WINDOWS_PYTHON313' if environment['windows_python313_verified'] else 'NOT_VERIFIED_ON_WINDOWS'
        acceptance_state = 'SUCCESS' if h02_status == 'EXECUTED_ON_WINDOWS_PYTHON313' and h06_status == 'PASS' else 'REVIEW_ONLY'
        status = dict(status=acceptance_state, status_scope='part2 computation, new tests, independent validation and review packaging; final H acceptance separately checked',
                      run_id=run_id, started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
                      new_tests=tests['status'], independent_validation=validation['status'], legacy_tests=legacy['status'],
                      h02_status=h02_status, h06_status=h06_status,
                      warnings=warnings, windows_python313_verified=environment['windows_python313_verified'], legacy_full_success_claimed=legacy['status'] == 'PASS')
        write_json(report / 'run_status.json', status)
        log += ['Independent recalculation and PNG validation: PASS', 'Input/code fingerprints unchanged before/after execution: PASS',
                'Part2 complete; preparing hash manifest and review ZIP.']
        (report / 'run.log').write_text('\n'.join(log) + '\n', encoding='utf-8')
        write_inventory(root, report, figures)
        write_manifest(root, report, figures)
        destination = root / 'reports/phase1/delivery' / ('PHASE1_PART2_REVIEW_' + run_id + '.zip')
        build_review_zip(root, report, figures, destination)
        archive_created = True
        latest = root / 'reports/phase1/descriptive/latest.json'
        temp = latest.with_suffix('.tmp')
        write_json(temp, dict(run_id=run_id, report=report.relative_to(root).as_posix(), figures=figures.relative_to(root).as_posix(),
                   review_zip=destination.relative_to(root).as_posix(), review_zip_sha256=sha256(destination)))
        temp.replace(latest)
        print(f'{acceptance_state}: {run_id}')
        print(f'New tests: {tests["passed"]}/{tests["tests_run"]} PASS; independent validation PASS')
        print(f'Legacy suite: {legacy["status"]}; H06: {h06_status}; Windows/Python 3.13 executed: {environment["windows_python313_verified"]}')
        print(f'Review ZIP: {destination}')
        return 0
    except Exception as exc:
        if archive_created and destination is not None:
            destination.unlink(missing_ok=True)
        failure = traceback.format_exc()
        if report is not None:
            write_json(report / 'run_status.json', dict(status='FAILED', run_id=run_id, error=str(exc), started_utc=started))
            (report / 'failure.txt').write_text(failure, encoding='utf-8')
        print(failure, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
