"""A06: stdlib-only evidence linking a preparation run to code, inputs and output bytes.

The stored checksums establish *local* consistency, not CDC signature or equivalence
of behavior on different operating systems. Failed/incomplete runs are not accepted.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

RAW_FILES = ('DEMO_L', 'SLQ_L', 'DPQ_L', 'OCQ_L', 'BMX_L')
PACKAGES = ('numpy', 'pandas', 'pyreadstat', 'scipy', 'matplotlib', 'statsmodels',
            'python-dateutil', 'pytz', 'tzdata')


def digest(path: Path) -> str:
    """Stream SHA-256 without loading large source files into RAM."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def _source_files(root: Path):
    """Files that affect code, data interpretation or program launch."""
    for folder in ('src', 'scripts', 'tests'):
        yield from (root / folder).glob('*.py')
    for name in ('requirements.txt', 'requirements-phase1-constraints.txt',
                 'run_phase1_windows.cmd', 'setup_windows.cmd', 'data/SHA256SUMS.txt'):
        p = root / name
        if p.is_file():
            yield p
    yield from (root / 'docs/cdc').glob('*.htm')
    yield from (root / 'docs/cdc').glob('*.json')
    yield from (root / 'reports/phase1/source_checks').glob('*.json')


def file_evidence(root: Path, paths):
    return {str(p.relative_to(root)).replace('\\', '/'): {'sha256': digest(p), 'bytes': p.stat().st_size}
            for p in sorted(set(paths), key=lambda x: str(x))}


def _package_versions():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def capture_environment(root: Path, run_id: str, command=None):
    root = Path(root).resolve()
    inputs = [root / 'data/raw' / (name + '.xpt') for name in RAW_FILES]
    evidence = file_evidence(root, inputs)
    code = file_evidence(root, _source_files(root))
    return {
        'schema_version': 2,
        'run_id': run_id,
        'utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version,
        'python_implementation': platform.python_implementation(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'executable': sys.executable,
        'cwd': str(Path.cwd()),
        'effective_root': str(root),
        'command': list(sys.argv if command is None else command),
        'packages': _package_versions(),
        'source_files': code,
        'input_files': evidence,
                                                                         
        'source_hashes': {k: v['sha256'] for k, v in code.items() if k.endswith('.py')},
        'requirements_sha256': code.get('requirements.txt', {}).get('sha256'),
        'scope': 'phase 1 preparation; no descriptive estimates, hypothesis tests, models or plots',
        'reproducibility_limit': 'Bitwise output equality is checked locally; cross-OS identity is not guaranteed.',
    }


def record_report_artifacts(root: Path, report: Path):
    """Called after the completed report is written; never includes its own manifest."""
    root = Path(root).resolve()
    return {'schema_version': 1, 'files': file_evidence(root, report.iterdir())}


def verify_run(root: Path, run_id: str | None = None, *, check_current=True):
    """Verify saved run bytes and optionally compare with CURRENT code/inputs/env.

    Returns a list of error strings. An old Work-v00 report cannot be certified as
    a result of new cumulative code: metadata/manifest absence is an explicit error.
    """
    root = Path(root).resolve()
    if run_id is None:
        pointer = root / 'reports/phase1/preparation/latest.json'
        if not pointer.is_file():
            return ['latest.json is missing']
        try:
            run_id = json.loads(pointer.read_text(encoding='utf-8'))['run_id']
        except (OSError, ValueError, KeyError) as e:
            return [f'latest.json is invalid: {e}']
    if not isinstance(run_id, str) or not run_id or '/' in run_id or '\\' in run_id or run_id in ('.', '..'):
        return ['invalid run ID']
    report = root / 'reports/phase1/preparation' / run_id
    errors = []
    try:
        env = json.loads((report / 'environment.json').read_text(encoding='utf-8'))
        summary = json.loads((report / 'summary.json').read_text(encoding='utf-8'))
        manifest = json.loads((report / 'report_artifacts.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        return [f'incomplete provenance: {e}']
    if env.get('schema_version') != 2 or manifest.get('schema_version') != 1:
        errors.append('legacy or unrecognized run metadata (cannot establish current-code lineage)')
    if env.get('run_id') != run_id:
        errors.append('environment run_id does not match selected report')
    if summary.get('status') not in ('PASS', 'PASS_WITH_WARNINGS'):
        errors.append('run summary does not indicate completed success')
    files = manifest.get('files')
    if not isinstance(files, dict):
        return errors + ['report artifact manifest has no file entries']
                                                                                       
    present = {str(p.relative_to(root)).replace('\\', '/') for p in report.iterdir() if p.is_file() and p.name != 'report_artifacts.json'}
    if set(files) != present:
        errors.append('report file set differs from sealed manifest')

    def compare_evidence(evidence, label):
        if not isinstance(evidence, dict) or not evidence:
            errors.append(label + ': no saved evidence')
            return
        for rel, expected in evidence.items():
                                                                                             
                                                                                       
            parts = Path(rel).parts
            p = root / rel
            if Path(rel).is_absolute() or '..' in parts or not rel:
                errors.append(f'{label}: path escapes root: {rel}')
                continue
            if not p.is_file():
                errors.append(f'{label}: missing {rel}')
            elif expected.get('sha256') != digest(p) or expected.get('bytes') != p.stat().st_size:
                errors.append(f'{label}: changed {rel}')

    compare_evidence(files, 'report')
    def safe_prepared_path(raw):
        if not isinstance(raw, str) or not raw:
            return None
        win_path = PureWindowsPath(raw)
        if win_path.is_absolute() or win_path.drive or '..' in win_path.parts:
            return None
        return raw.replace('\\', '/')

    processed_paths = {safe_prepared_path(rec.get('path')) for rec in summary.get('prepared', [])}
    if processed_paths:
        produced_dir = root / 'data/processed' / run_id
        if produced_dir.is_dir():
            observed_paths = {str(p.relative_to(root)).replace('\\', '/') for p in produced_dir.iterdir() if p.is_file()}
            if observed_paths != processed_paths:
                errors.append('processed output file set differs from run summary')
    for rec in summary.get('prepared', []):
        rel = safe_prepared_path(rec.get('path'))
        p = root / rel if rel is not None else None
        if p is None or not p.is_file() or digest(p) != rec.get('sha256') or p.stat().st_size != rec.get('bytes'):
            errors.append(f'processed output missing or changed: {rec.get("path")}')
    if check_current:
        current_paths = {str(p.relative_to(root)).replace('\\', '/') for p in _source_files(root)}
        recorded_paths = env.get('source_files')
        if isinstance(recorded_paths, dict) and set(recorded_paths) != current_paths:
            errors.append('code/config: file set differs from recorded run')
        compare_evidence(recorded_paths, 'code/config')
        compare_evidence(env.get('input_files'), 'raw input')
        previous_versions = env.get('packages')
        if not isinstance(previous_versions, dict) or not previous_versions:
            errors.append('installed package versions not recorded')
        else:
            current_versions = _package_versions()
            for name, old in previous_versions.items():
                if old != current_versions.get(name):
                    errors.append(f'package version differs: {name} recorded={old}, current={current_versions.get(name)}')
        if env.get('python') != sys.version:
            errors.append('Python interpreter version/build differs from recorded run')
        if env.get('platform') != platform.platform():
            errors.append('OS/platform differs from recorded run (bitwise reproduction not established)')
    return errors
