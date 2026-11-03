from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = 'SEND_THIS_TO_CHATGPT_PART2.zip'
SUMMARY = 'PART2_RESULT_SUMMARY.txt'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_root_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Pointer escapes project directory')
    return path


def check_fresh_bundle(root, before_id, before_dirs):
    pointer_path = root / 'reports/phase1/descriptive/latest.json'
    pointer = read_json(pointer_path)
    run_id = pointer['run_id']
    if not run_id.startswith('describe_') or run_id == before_id or run_id in before_dirs:
        raise RuntimeError('No fresh descriptive run; refusing to upload older outputs')
    report = safe_root_path(root, pointer['report'])
    archive = safe_root_path(root, pointer['review_zip'])
    if report.name != run_id or not archive.is_file() or not report.is_dir():
        raise RuntimeError('Fresh output pointer does not match new run files')
    if digest(archive) != pointer['review_zip_sha256']:
        raise RuntimeError('New review archive hash does not match latest pointer')
    status = read_json(report / 'run_status.json')
    tests = read_json(report / 'tests.json')
    validation = read_json(report / 'validation.json')
    if status.get('run_id') != run_id or status.get('status') not in ('REVIEW_ONLY', 'SUCCESS'):
        raise RuntimeError('Run status incomplete or stale')
    if validation.get('status') != 'PASS' or validation.get('run_id') != run_id:
        raise RuntimeError('Independent validation did not pass for fresh run')
    if tests.get('status') != 'PASS' or tests.get('passed') != tests.get('tests_run') or tests.get('tests_run', 0) <= 0:
        raise RuntimeError('Tests did not completely pass for fresh run')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError('Review ZIP CRC failure')
        names = set(z.namelist())
        prefix = 'StatisticsProject/'
        required = {
            prefix + 'PART2_REVIEW_RECEIPT.json',
            prefix + pointer['report'].replace('\\', '/') + '/run_status.json',
            prefix + pointer['report'].replace('\\', '/') + '/validation.json',
            prefix + pointer['report'].replace('\\', '/') + '/tests.json',
            prefix + pointer['report'].replace('\\', '/') + '/legacy_tests.json',
            prefix + pointer['report'].replace('\\', '/') + '/interpretation_FA.md',
            prefix + pointer['report'].replace('\\', '/') + '/output_inventory.csv',
            prefix + pointer['report'].replace('\\', '/') + '/manifest.json',
            prefix + 'src/phase1_describe.py',
            prefix + 'scripts/phase1_part2_delivery.py',
            prefix + 'data/processed/local_20261103T142809_850028Z/nhanes_prepared_all.csv.gz',
            prefix + 'data/processed/local_20261103T142809_850028Z/nhanes_prepared_adult18.csv.gz',
        }
        for name in ('01_phq9_distribution.png', '02_duration_difference.png', '03_midpoint_difference.png', '04_phq9_age_groups.png', '05_weighted_sex.png'):
            if not any(p.endswith('/' + name) and '/figures/phase1/descriptive/' in '/' + p for p in names):
                raise RuntimeError('Expected chart is missing: ' + name)
        if not required.issubset(names):
            raise RuntimeError('Review ZIP missing: ' + ', '.join(sorted(required - names)))
        if any('/data/raw/' in x or '/.venv/' in x or x.lower().endswith('.xpt') for x in names):
            raise RuntimeError('Review ZIP contains a forbidden raw or virtual environment file')
        receipt = json.loads(z.read(prefix + 'PART2_REVIEW_RECEIPT.json'))
        if receipt.get('run_id') != run_id or receipt.get('status') != status['status']:
            raise RuntimeError('Review receipt and fresh run do not agree')
        manifest = json.loads(z.read(prefix + pointer['report'].replace('\\', '/') + '/manifest.json'))
        if manifest.get('run_id') != run_id or manifest.get('status') != status['status']:
            raise RuntimeError('Manifest and fresh run do not agree')
        if receipt.get('manifest_sha256') != hashlib.sha256(z.read(prefix + pointer['report'].replace('\\', '/') + '/manifest.json')).hexdigest():
            raise RuntimeError('Review receipt manifest SHA-256 mismatch')
        for entry in manifest['files']:
            member = prefix + entry['path']
            if member not in names:
                raise RuntimeError('Manifest entry missing from ZIP: ' + member)
            content = z.read(member)
            if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != entry['sha256']:
                raise RuntimeError('Manifest entry corrupted: ' + member)
    return archive, status, tests


def diagnostic_archive(root, target, message, log, new_dirs, code):
    files = []
    output = root / 'reports/phase1/descriptive'
    for name in sorted(new_dirs):
        folder = output / name
        if not folder.is_dir():
            continue
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix.lower() in ('.txt', '.json', '.log', '.md', '.csv'):
                files.append(path)
    receipt = dict(status='FAILED', note='Diagnostics only; not a valid analysis delivery',
                   utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   command_return_code=code, failure=message, new_run_folders=sorted(new_dirs))
    temp = target.with_suffix('.partial')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr('PART2_DIAGNOSTIC_STATUS.json', json.dumps(receipt, ensure_ascii=False, indent=2))
        z.writestr('PART2_LAUNCHER_LOG.txt', log)
        for p in files:
            z.write(p, 'StatisticsProject/' + p.relative_to(root).as_posix())
    os.replace(temp, target)
    return target


def write_summary(path, lines):
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')


def main(root=ROOT):
    root = Path(root).resolve()
    target = root / OUTPUT
    summary = root / SUMMARY
    if target.exists():
        target.unlink()
    if summary.exists():
        summary.unlink()
    before_path = root / 'reports/phase1/descriptive/latest.json'
    before_id = read_json(before_path).get('run_id') if before_path.exists() else None
    reports = root / 'reports/phase1/descriptive'
    before_dirs = {p.name for p in reports.iterdir() if p.is_dir()} if reports.is_dir() else set()
    command = [sys.executable, '-X', 'utf8', str(root / 'scripts/phase1_part2_delivery.py'), '--root', str(root)]
    print('Running fresh NHANES Part 2 analysis, all new tests, independent validation and legacy audit...', flush=True)
    output = ''
    code = 1
    try:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding='utf-8', errors='replace')
        output = result.stdout + '\n' + result.stderr
        code = result.returncode
        now_dirs = {p.name for p in reports.iterdir() if p.is_dir()}
        new_dirs = now_dirs - before_dirs
        if code != 0:
            raise RuntimeError('Analysis runner returned a failure status. Full diagnostics are in the single ZIP.')
        archive, status, tests = check_fresh_bundle(root, before_id, before_dirs)
        with tempfile.NamedTemporaryFile(dir=root, prefix='.part2_copy_', suffix='.zip', delete=False) as handle:
            temp = Path(handle.name)
        try:
            shutil.copyfile(archive, temp)
            if digest(temp) != digest(archive):
                raise RuntimeError('Copied upload ZIP does not match source SHA-256')
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        h02 = status.get('h02_status', 'UNKNOWN')
        h06 = status.get('h06_status', 'UNKNOWN')
        lines = ['NHANES Phase 1 Part 2 — fresh real-data analysis',
                 'Result: ' + status['status'], 'Run: ' + status['run_id'],
                 f'Part 2 tests: {tests["passed"]}/{tests["tests_run"]} PASS',
                 'Independent numeric validation: PASS', 'H02: ' + h02, 'H06: ' + h06,
                 'All current-run reports and figures remain in reports/phase1/descriptive and figures/phase1/descriptive.',
                 'UPLOAD EXACTLY THIS FILE: ' + OUTPUT,
                 'REVIEW_ONLY is not final approval; the uploaded ZIP must still be audited.']
        write_summary(summary, lines)
        print('\n'.join(lines), flush=True)
        return 0
    except Exception as error:
        details = traceback.format_exc()
        now_dirs = {p.name for p in reports.iterdir() if p.is_dir()} if reports.is_dir() else set()
        new_dirs = now_dirs - before_dirs
        diagnostic_archive(root, target, str(error), output + '\n' + details, new_dirs, code)
        lines = ['NHANES Phase 1 Part 2 — RUN FAILED', str(error),
                 'A diagnostic ZIP was generated. Upload exactly this file: ' + OUTPUT,
                 'The diagnostic ZIP is NOT an approved analysis output.']
        write_summary(summary, lines)
        print('\n'.join(lines), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
