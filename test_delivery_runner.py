"""Adversarial tests: only a complete, successful CURRENT run may be exported."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from phase1_delivery import (REQUIRED_REPORTS, REQUIRED_PREPARED,
                             REQUIRED_TESTS, choose_files, build_zip)


class DeliveryRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run_id = 'local_example'
        self.test_run_id = 'tests_example'
        self.report = self.root / 'reports/phase1/preparation' / self.run_id
        self.prepared = self.root / 'data/processed' / self.run_id
        self.tests = self.root / 'reports/phase1/test_runs' / self.test_run_id
        for folder, names in ((self.report, REQUIRED_REPORTS),
                              (self.prepared, REQUIRED_PREPARED),
                              (self.tests, REQUIRED_TESTS)):
            folder.mkdir(parents=True)
            for name in names:
                (folder/name).write_text('fixture', encoding='utf-8')
        self.summary = {'status': 'PASS_WITH_WARNINGS', 'checks': {'WARN': 1, 'FAIL': 0},
                        'sample_main': 50, 'rows_all': 100}
        (self.report/'summary.json').write_text(json.dumps(self.summary))
        self.test_result = {'status': 'PASS', 'tests_run': 10, 'skipped': 0}
        (self.tests/'tests.json').write_text(json.dumps(self.test_result))
        ptr = self.root/'reports/phase1/preparation/latest.json'
        ptr.write_text(json.dumps({'run_id': self.run_id}))
        (self.root/'src').mkdir()
        (self.root/'src/prepare.py').write_text('print(1)')
        (self.root/'docs/cdc').mkdir(parents=True)
        for name in ('DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L'):
            (self.root/'docs/cdc'/(name+'.htm')).write_text('codebook fixture')
        (self.root/'data/raw').mkdir()
        (self.root/'data/raw/DEMO_L.xpt').write_bytes(b'PRIVATE DATA')

    def test_successful_package_excludes_raw_files_and_old_runs(self):
        historical = self.root/'reports/phase1/preparation/old_work_run'
        historical.mkdir()
        (historical/'fake.csv').write_text('OLD')
        files, summary, result = choose_files(self.root, self.run_id, self.test_run_id)
        dest = self.root/'review.zip'
        receipt = build_zip(self.root, dest, files, summary, result, self.run_id, self.test_run_id)
        self.assertTrue(dest.is_file())
        self.assertEqual(receipt['run_id'], self.run_id)
        with zipfile.ZipFile(dest) as z:
            self.assertIsNone(z.testzip())
            names = z.namelist()
            self.assertIn('DELIVERY_RECEIPT.json', names)
            self.assertIn('StatisticsProject/src/prepare.py', names)
            self.assertNotIn('StatisticsProject/data/raw/DEMO_L.xpt', names)
            self.assertFalse(any('old_work_run' in n for n in names))
            for name in REQUIRED_REPORTS:
                self.assertIn(f'StatisticsProject/reports/phase1/preparation/{self.run_id}/{name}', names)
            for name in REQUIRED_PREPARED:
                self.assertIn(f'StatisticsProject/data/processed/{self.run_id}/{name}', names)
            for name in REQUIRED_TESTS:
                self.assertIn(f'StatisticsProject/reports/phase1/test_runs/{self.test_run_id}/{name}', names)

    def test_missing_required_report_blocks_export(self):
        (self.report/'survey_design_psu_cells.csv').unlink()
        with self.assertRaisesRegex(RuntimeError, 'Missing mandatory'):
            choose_files(self.root, self.run_id, self.test_run_id)

    def test_failed_tests_block_export(self):
        result = {**self.test_result, 'status': 'FAIL_OR_INCOMPLETE'}
        (self.tests/'tests.json').write_text(json.dumps(result))
        with self.assertRaisesRegex(RuntimeError, 'tests failed'):
            choose_files(self.root, self.run_id, self.test_run_id)

    def test_skipped_tests_block_export(self):
        result = {**self.test_result, 'skipped': 1}
        (self.tests/'tests.json').write_text(json.dumps(result))
        with self.assertRaisesRegex(RuntimeError, 'skipped'):
            choose_files(self.root, self.run_id, self.test_run_id)

    def test_failed_preparation_blocks_export(self):
        summary = {**self.summary, 'status': 'FAIL'}
        (self.report/'summary.json').write_text(json.dumps(summary))
        with self.assertRaisesRegex(RuntimeError, 'non-successful'):
            choose_files(self.root, self.run_id, self.test_run_id)

    def test_old_run_pointer_blocks_export(self):
        (self.root/'reports/phase1/preparation/latest.json').write_text(json.dumps({'run_id': 'old'}))
        with self.assertRaisesRegex(RuntimeError, 'mismatch'):
            choose_files(self.root, self.run_id, self.test_run_id)

    def test_existing_archive_never_overwritten(self):
        files, summary, result = choose_files(self.root, self.run_id, self.test_run_id)
        dest = self.root/'review.zip'
        dest.write_bytes(b'original')
        with self.assertRaises(FileExistsError):
            build_zip(self.root, dest, files, summary, result, self.run_id, self.test_run_id)
        self.assertEqual(dest.read_bytes(), b'original')


if __name__ == '__main__':
    unittest.main()

class NativePackageCheckTests(unittest.TestCase):
    def test_import_shim_without_installed_distribution_is_rejected(self):
        from unittest.mock import patch
        from importlib.metadata import PackageNotFoundError
        from contextlib import redirect_stdout
        import io
        sys.path.insert(0, str(ROOT/'scripts'))
        import check_packages
        real_import = __import__('importlib').import_module
        def fake_import(name, *args, **kwargs):
            if name == 'pyreadstat':
                return type('FakeReadstat', (), {'read_xport': staticmethod(lambda *a: None)})()
            return real_import(name, *args, **kwargs)
        with patch.object(check_packages.importlib, 'import_module', side_effect=fake_import), \
             patch.object(check_packages.metadata, 'version', side_effect=PackageNotFoundError('pyreadstat')):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(check_packages.main(), 1)
