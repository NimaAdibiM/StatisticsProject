"""One-command Windows-first NHANES preparation, validation and review export.

Runs the native (installed) Python stack. Never substitutes a mock reader, installs
packages, changes raw XPT files, or marks an incomplete run as successful.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_REPORTS = {
    'checks.csv', 'summary.json', 'environment.json', 'provenance.csv',
    'independent_decoder.csv', 'structure.csv', 'identifier_audit.csv',
    'raw_variable_dictionary.csv', 'codebook_structure.csv', 'codebook_frequencies.csv',
    'codebook_parsed.json', 'raw_quality.csv', 'joins.csv', 'pairwise_coverage.csv',
    'join_unmatched_ids.csv', 'file_eligibility_audit.csv', 'merged_quality.csv',
    'missingness_reasons_by_person.csv', 'flagged_records.csv',
    'sample_flow.csv', 'sample_counts.csv', 'sample_exclusion_flags.csv',
    'weight_states.csv', 'survey_design_cells.csv', 'survey_design_psu_cells.csv',
    'survey_design_summary.csv', 'derived_variable_semantics.csv',
    'prepared_columns.csv', 'report_artifacts.json',
}
REQUIRED_PREPARED = {'nhanes_prepared_all.csv.gz', 'nhanes_prepared_adult18.csv.gz'}
REQUIRED_TESTS = {'environment.json', 'tests.txt', 'tests.json'}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def unique_id():
    return datetime.now(timezone.utc).strftime('local_%Y%m%dT%H%M%S_%fZ')


def run_command(root: Path, logfile, label: str, argv: list[str]):
    print(f'\n=== {label} ===', flush=True)
    logfile.write(f'\n=== {label} ===\nCOMMAND: {argv!r}\n')
    logfile.flush()
    with subprocess.Popen(argv, cwd=root, text=True, encoding='utf-8',
                          errors='replace', stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            logfile.write(line)
        code = process.wait()
    logfile.write(f'EXIT CODE: {code}\n')
    logfile.flush()
    if code:
        raise RuntimeError(f'{label} failed (exit code {code})')


def choose_files(root: Path, run_id: str, test_run_id: str):
    report = root / 'reports/phase1/preparation' / run_id
    prepared = root / 'data/processed' / run_id
    tests = root / 'reports/phase1/test_runs' / test_run_id
    for directory, required in [(report, REQUIRED_REPORTS), (prepared, REQUIRED_PREPARED),
                                (tests, REQUIRED_TESTS)]:
        existing = {p.name for p in directory.iterdir() if p.is_file()}
        missing = sorted(required - existing)
        if missing:
            raise RuntimeError(f'Missing mandatory outputs in {directory.name}: {missing}')
    summary = json.loads((report/'summary.json').read_text(encoding='utf-8'))
    result = json.loads((tests/'tests.json').read_text(encoding='utf-8'))
    pointer = json.loads((root/'reports/phase1/preparation/latest.json').read_text(encoding='utf-8'))
    if pointer.get('run_id') != run_id or summary.get('status') not in ('PASS','PASS_WITH_WARNINGS'):
        raise RuntimeError('Run pointer/summary mismatch or non-successful preparation')
    if summary.get('checks', {}).get('FAIL', 0) or result.get('status') != 'PASS' or result.get('skipped', 0):
        raise RuntimeError('Preparation check FAIL or tests failed/skipped')
    if result.get('tests_run', 0) < 1:
        raise RuntimeError('No real tests executed')
    files = [p for folder in (report, prepared, tests) for p in folder.iterdir() if p.is_file()]
    files.append(root/'reports/phase1/preparation/latest.json')
    files += [p for name in ('src', 'scripts', 'tests') for p in (root/name).glob('*.py')]
    files += [p for p in (root/'docs/cdc').iterdir() if p.suffix.lower() in ('.htm','.json')]
    files += [p for p in (root/'reports/phase1/source_checks').glob('*.json')]
    for name in ('.gitignore', 'README.md', 'PREPARATION_README_FA.md',
                 'PROJECT_CARD.md', 'run_phase1_windows.cmd', 'setup_windows.cmd',
                 'requirements.txt', 'requirements-phase1-constraints.txt',
                 'data/README.md', 'data/SHA256SUMS.txt',
                 'docs/PREPARATION_DECISIONS.md', 'docs/REVIEW_CHANGELOG.md'):
        p = root/name
        if p.is_file():
            files.append(p)
    return files, summary, result


def build_zip(root: Path, dest: Path, files: list[Path], summary: dict, result: dict,
              run_id: str, test_run_id: str):
    if dest.exists():
        raise FileExistsError(dest)
    artifacts = {}
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel.startswith('data/raw/') or rel.startswith('.venv/') or p.suffix.lower() == '.xpt':
            raise RuntimeError('Raw data or private environment entered the export list')
        artifacts[rel] = {'sha256': digest(p), 'bytes': p.stat().st_size}
    receipt = {
        'status': 'READY_FOR_INDEPENDENT_REVIEW_NOT_FINAL_APPROVAL',
        'run_id': run_id, 'test_run_id': test_run_id,
        'summary': {'status': summary['status'], 'checks': summary.get('checks', {}),
                    'rows_all': summary.get('rows_all'), 'sample_main': summary.get('sample_main')},
        'tests': {'status': result['status'], 'tests_run': result['tests_run'],
                  'skipped': result.get('skipped', 0)},
        'contains_raw_xpt': False,
        'contents_sha256': artifacts,
        'note': 'One newly executed preparation + test run with sources. Not a claim of scientific final approval.',
    }
    temp = dest.with_suffix('.partial')
    try:
        with zipfile.ZipFile(temp, mode='x', compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                             allowZip64=True) as archive:
            for rel, entry in sorted(artifacts.items()):
                archive.write(root / rel, arcname='StatisticsProject/' + rel)
            archive.writestr('DELIVERY_RECEIPT.json', json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
        with zipfile.ZipFile(temp) as archive:
            bad = archive.testzip()
            if bad:
                raise RuntimeError(f'ZIP integrity failure: {bad}')
            names = set(archive.namelist())
            if len(names) != len(artifacts) + 1 or any('/data/raw/' in n or '/.venv/' in n for n in names):
                raise RuntimeError('ZIP unexpectedly includes private/duplicate entries')
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    run_id = unique_id()
    logs = root/'reports/phase1/launcher_logs'
    logs.mkdir(parents=True, exist_ok=True)
    logfile = logs / (run_id + '.txt')
    print('PROJECT:', root, '\nPYTHON:', sys.executable, '\nLOG:', logfile, flush=True)
    try:
        with logfile.open('x', encoding='utf-8') as stream:
            commands = [
                ('Required packages', [sys.executable, 'scripts/check_packages.py']),
                ('Five raw files SHA-256', [sys.executable, 'scripts/verify_data.py']),
                ('Full native preparation', [sys.executable, 'src/phase1_prepare.py', '--run-id', run_id]),
            ]
            for label, cmd in commands:
                run_command(root, stream, label, cmd)
            old = set((root/'reports/phase1/test_runs').glob('tests_*')) if (root/'reports/phase1/test_runs').exists() else set()
            run_command(root, stream, 'Entire automated test suite', [sys.executable, 'scripts/run_tests.py'])
            now = set((root/'reports/phase1/test_runs').glob('tests_*'))
            created = now - old
            if len(created) != 1:
                raise RuntimeError(f'Expected exactly one new test run; found {len(created)}')
            test_run_id = next(iter(created)).name
            run_command(root, stream, 'Version-specific output verification',
                        [sys.executable, 'scripts/verify_run.py', '--run-id', run_id])
            files, summary, test_summary = choose_files(root, run_id, test_run_id)
            out = root/'reports/phase1/delivery'
            out.mkdir(parents=True, exist_ok=True)
            zip_path = out/f'PHASE1_PART1_REVIEW_{run_id}.zip'
            receipt = build_zip(root, zip_path, files, summary, test_summary, run_id, test_run_id)
            stream.write('\nSUCCESS: ' + str(zip_path) + '\n')
        print('\n' + '='*65)
        print('SUCCESS: Preparation, all tests, verification and packaging completed.')
        print('Send this ONE file for scientific review:')
        print(zip_path)
        print('RESULT:', f"{receipt['tests']['tests_run']} tests; ",
              f"{receipt['summary']['checks'].get('WARN', 0)} warnings", sep='')
        print('='*65)
        return 0
    except Exception as exc:
        with logfile.open('a', encoding='utf-8') as stream:
            stream.write('\nFAILED: ' + repr(exc) + '\n')
        print('\nFAILED:', exc)
        print('Send the error log to review:', logfile)
        print('No successful delivery ZIP was created for this run.')
        return 1


if __name__ == '__main__':
    sys.exit(main())
