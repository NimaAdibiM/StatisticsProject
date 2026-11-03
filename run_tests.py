"""Run test suite; store results separately from immutable preparation reports."""
from __future__ import annotations

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reproducibility import capture_environment


def new_test_result_dir(root: Path, run_id: str | None = None):
    """New, non-overwriting location; never modify any prior preparation run."""
    run_id = run_id or datetime.now(timezone.utc).strftime('tests_%Y%m%dT%H%M%S_%fZ')
    if not run_id.startswith('tests_') or '/' in run_id or '\\' in run_id or run_id in ('.', '..'):
        raise ValueError('invalid test run ID')
    path = Path(root) / 'reports/phase1/test_runs' / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def main():
    report = new_test_result_dir(ROOT)
                                                                           
    try:
        (report / 'environment.json').write_text(
            json.dumps(capture_environment(ROOT, report.name, command=sys.argv), indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8')
    except (OSError, ValueError) as exc:
        (report / 'setup_failure.txt').write_text(str(exc) + '\n', encoding='utf-8')
        print('FAIL: cannot document test-run inputs:', exc)
        return 1
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_*.py')
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    output = stream.getvalue()
    print(output, end='')
    (report / 'tests.txt').write_text(output, encoding='utf-8')
    summary = dict(utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                   tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                   skipped=len(result.skipped), expected_failures=len(result.expectedFailures),
                   unexpected_successes=len(result.unexpectedSuccesses),
                   status='PASS' if result.wasSuccessful() and not result.skipped else 'FAIL_OR_INCOMPLETE',
                   failure_names=[str(t) for t, _ in result.failures + result.errors],
                   report=str(report.relative_to(ROOT)),
                   note='Test outcomes belong to this test-run directory, not to an older preparation run.')
    (report / 'tests.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return 0 if summary['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
