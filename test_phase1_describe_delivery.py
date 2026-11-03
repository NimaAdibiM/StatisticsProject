from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from phase1_describe import write_json, sha256, verify_part1
from phase1_part2_delivery import ensure_exportable, build_review_zip, check_legacy_limitations
from phase1_part2_verify import verify_manifest


class DeliveryNegativeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.report = self.root / 'reports/phase1/descriptive/describe_test'
        self.figures = self.root / 'figures/phase1/descriptive/describe_test'
        self.report.mkdir(parents=True)
        self.figures.mkdir(parents=True)
        source = self.root / 'input'
        source.write_text('real-input-marker', encoding='utf-8')
        write_json(self.report / 'run_status.json', dict(status='REVIEW_ONLY', run_id='describe_test'))
        write_json(self.report / 'tests.json', dict(status='PASS', tests_run=1, failures=0, errors=0, skipped=0))
        write_json(self.report / 'validation.json', dict(status='PASS', run_id='describe_test'))
        write_json(self.report / 'provenance.json', dict(input_hashes={'input': sha256(source)}, code_hashes={'input': sha256(source)}))
        write_json(self.report / 'manifest.json', dict(files=[dict(path='input', bytes=source.stat().st_size, sha256=sha256(source))]))

    def test_known_environment_blockers_documented(self):
        check_legacy_limitations(dict(failures=0, errors=1, environment_blockers=[{'reason': 'missing raw XPT'}]))

    def test_windows_rejects_known_environment_blocker(self):
        legacy = dict(status='FAIL_OR_INCOMPLETE', tests_run=3, passed=2, errors=1,
                      failures=0, skipped=0, environment_blockers=[{'reason': 'missing raw XPT'}])
        check_legacy_limitations(legacy, require_complete=False)
        with self.assertRaises(RuntimeError):
            check_legacy_limitations(legacy, require_complete=True)

    def test_windows_rejects_legacy_skip_or_partial_suite(self):
        for case in (dict(status='FAIL_OR_INCOMPLETE', tests_run=2, passed=1, errors=0, failures=0, skipped=1),
                     dict(status='PASS', tests_run=2, passed=1, errors=0, failures=0, skipped=0)):
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                check_legacy_limitations(case, require_complete=True)
        check_legacy_limitations(dict(status='PASS', tests_run=2, passed=2, errors=0, failures=0, skipped=0), require_complete=True)

    def test_windows_historical_skip_is_reported_not_falsely_passed(self):
        write_json(self.report / 'legacy_tests.json', dict(status='FAIL_OR_INCOMPLETE', tests_run=3, passed=2,
                   errors=0, failures=0, skipped=1, environment_blockers=[], unexpected_errors=[],
                   known_historical_skips=[{'test': 'old.archive_check', 'reason': 'Archive of original Work release not present'}],
                   unexpected_skips=[]))
        write_json(self.report / 'run_status.json', dict(status='REVIEW_ONLY', run_id='describe_test',
                   windows_python313_verified=True, legacy_full_success_claimed=False,
                   legacy_tests='FAIL_OR_INCOMPLETE', h06_status='INCOMPLETE_DOCUMENTED'))
        self.assertEqual(ensure_exportable(self.root, self.report, 'describe_test')['h06_status'], 'INCOMPLETE_DOCUMENTED')

    def test_windows_rejects_unexplained_skip_and_fabricated_h06(self):
        write_json(self.report / 'legacy_tests.json', dict(status='FAIL_OR_INCOMPLETE', tests_run=3, passed=2,
                   errors=0, failures=0, skipped=1, environment_blockers=[], unexpected_errors=[],
                   known_historical_skips=[], unexpected_skips=[]))
        write_json(self.report / 'run_status.json', dict(status='REVIEW_ONLY', run_id='describe_test',
                   windows_python313_verified=True, legacy_full_success_claimed=False,
                   legacy_tests='FAIL_OR_INCOMPLETE', h06_status='INCOMPLETE_DOCUMENTED'))
        with self.assertRaises(RuntimeError):
            ensure_exportable(self.root, self.report, 'describe_test')
        write_json(self.report / 'run_status.json', dict(status='SUCCESS', run_id='describe_test',
                   windows_python313_verified=True, legacy_full_success_claimed=True,
                   legacy_tests='FAIL_OR_INCOMPLETE', h06_status='PASS'))
        with self.assertRaises(RuntimeError):
            ensure_exportable(self.root, self.report, 'describe_test')

    def test_windows_receipt_cannot_claim_success_when_legacy_incomplete(self):
        write_json(self.report / 'run_status.json', dict(status='SUCCESS', run_id='describe_test',
                   windows_python313_verified=True, legacy_full_success_claimed=False))
        with self.assertRaises(RuntimeError):
            ensure_exportable(self.root, self.report, 'describe_test')

    def test_zero_legacy_tests_block_export(self):
        with self.assertRaises(RuntimeError):
            check_legacy_limitations(dict(tests_run=0, passed=0, failures=0, errors=0, skipped=0))

    def test_unexpected_legacy_failure_blocks(self):
        for value in (dict(failures=1), dict(unexpected_errors=['bad']), dict(errors=2, environment_blockers=[]), dict(unexpected_skips=['bad'])):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                check_legacy_limitations(value)

    def test_healthy_gate(self):
        self.assertEqual(ensure_exportable(self.root, self.report, 'describe_test')['status'], 'REVIEW_ONLY')

    def test_h02_h06_unverified_block_success_receipt(self):
        for h02, h06 in (('NOT_VERIFIED_ON_WINDOWS', 'INCOMPLETE_DOCUMENTED'),
                         ('EXECUTED_ON_WINDOWS_PYTHON313', 'INCOMPLETE_DOCUMENTED'),
                         ('NOT_VERIFIED_ON_WINDOWS', 'PASS')):
            with self.subTest(h02=h02, h06=h06):
                write_json(self.report / 'run_status.json', dict(status='SUCCESS', run_id='describe_test',
                           h02_status=h02, h06_status=h06,
                           windows_python313_verified=h02 == 'EXECUTED_ON_WINDOWS_PYTHON313',
                           legacy_full_success_claimed=h06 == 'PASS'))
                with self.assertRaises(RuntimeError):
                    ensure_exportable(self.root, self.report, 'describe_test')

    def test_failure_blocks_export(self):
        write_json(self.report / 'run_status.json', dict(status='FAILED', run_id='describe_test'))
        with self.assertRaises(RuntimeError):
            ensure_exportable(self.root, self.report, 'describe_test')

    def test_stale_identity_blocks_export(self):
        with self.assertRaises(RuntimeError):
            ensure_exportable(self.root, self.report, 'describe_other')

    def test_skipped_or_failed_or_zero_tests_block_export(self):
        for value in (dict(status='FAIL', tests_run=1), dict(status='PASS', tests_run=1, skipped=1), dict(status='PASS', tests_run=0)):
            with self.subTest(value=value):
                write_json(self.report / 'tests.json', value)
                with self.assertRaises(RuntimeError):
                    ensure_exportable(self.root, self.report, 'describe_test')

    def test_missing_validation_blocks_export(self):
        (self.report / 'validation.json').unlink()
        with self.assertRaises(FileNotFoundError):
            ensure_exportable(self.root, self.report, 'describe_test')

    def test_input_mutation_blocks_export(self):
        (self.root / 'input').write_text('changed')
        with self.assertRaises(AssertionError):
            ensure_exportable(self.root, self.report, 'describe_test')

    def test_manifest_tamper_blocks_export(self):
        (self.root / 'input').write_text('changed')
        with self.assertRaises(AssertionError):
            verify_manifest(self.root, self.report)

    def test_existing_zip_not_overwritten(self):
        path = self.root / 'review.zip'
        path.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            build_review_zip(self.root, self.report, self.figures, path)
        self.assertEqual(path.read_bytes(), b'keep')

    def test_review_omissions_explicit_and_limited(self):
        spec = self.root / 'docs/part2/part1_reference_hashes.json'
        spec.parent.mkdir(parents=True)
        write_json(spec, dict(files=[dict(path='reports/phase1/source_checks/old.json', bytes=0, sha256='missing')]))
        with self.assertRaises(ValueError):
            verify_part1(self.root)
        write_json(self.root / 'PART2_REVIEW_RECEIPT.json', dict(package_kind='part2_review'))
        result = verify_part1(self.root)
        self.assertEqual(result['historical_reports_omitted'], ['reports/phase1/source_checks/old.json'])
        write_json(spec, dict(files=[dict(path='src/old.py', bytes=0, sha256='missing')]))
        with self.assertRaises(ValueError):
            verify_part1(self.root)

    def test_preservation_rejects_changed_old_code(self):
        source = self.root / 'old.py'
        source.write_text('x=1\n')
        spec = self.root / 'docs/part2/part1_reference_hashes.json'
        spec.parent.mkdir(parents=True)
        write_json(spec, dict(files=[dict(path='old.py', bytes=source.stat().st_size, sha256=sha256(source))]))
        self.assertEqual(verify_part1(self.root)['status'], 'PASS')
        source.write_text('x=2\n')
        with self.assertRaises(ValueError):
            verify_part1(self.root)

    def test_preservation_accepts_only_append_to_readme(self):
        source = self.root / 'README.md'
        source.write_bytes(b'original\n')
        spec = self.root / 'docs/part2/part1_reference_hashes.json'
        spec.parent.mkdir(parents=True)
        write_json(spec, dict(files=[dict(path='README.md', bytes=source.stat().st_size, sha256=sha256(source))]))
        source.write_bytes(b'original\nnew section\n')
        self.assertEqual(verify_part1(self.root)['status'], 'PASS')
        source.write_bytes(b'changed\nnew section\n')
        with self.assertRaises(ValueError):
            verify_part1(self.root)


if __name__ == '__main__':
    unittest.main()
