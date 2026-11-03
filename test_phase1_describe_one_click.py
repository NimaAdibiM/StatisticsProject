from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import part2_one_click as launcher


class OneClickTests(unittest.TestCase):
    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('../outside', '/absolute', '../../etc/hosts'):
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        launcher.safe_root_path(root, name)

    def test_old_pointer_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pointer = root / 'reports/phase1/descriptive/latest.json'
            pointer.parent.mkdir(parents=True)
            pointer.write_text(json.dumps(dict(run_id='describe_unchanged')), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'No fresh'):
                launcher.check_fresh_bundle(root, 'describe_unchanged', {'describe_unchanged'})

    def test_missing_new_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pointer = root / 'reports/phase1/descriptive/latest.json'
            pointer.parent.mkdir(parents=True)
            pointer.write_text(json.dumps(dict(run_id='describe_fresh', report='reports/phase1/descriptive/describe_fresh',
                                               review_zip='reports/phase1/delivery/missing.zip', review_zip_sha256='0')), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'does not match new run'):
                launcher.check_fresh_bundle(root, 'describe_old', {'describe_old'})

    def test_diagnostic_archive_is_not_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'reports/phase1/descriptive/describe_fresh'
            folder.mkdir(parents=True)
            (folder / 'failure.txt').write_text('real failure', encoding='utf-8')
            archive = root / launcher.OUTPUT
            launcher.diagnostic_archive(root, archive, 'test error', 'trace evidence', {'describe_fresh'}, 1)
            with zipfile.ZipFile(archive) as bundle:
                self.assertIsNone(bundle.testzip())
                receipt = json.loads(bundle.read('PART2_DIAGNOSTIC_STATUS.json'))
                self.assertEqual(receipt['status'], 'FAILED')
                self.assertIn('StatisticsProject/reports/phase1/descriptive/describe_fresh/failure.txt', bundle.namelist())
                self.assertNotIn('PART2_REVIEW_RECEIPT.json', bundle.namelist())

    def test_failed_run_replaces_old_zip_with_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / launcher.OUTPUT).write_bytes(b'old archived success')
            with patch.object(launcher.subprocess, 'run', return_value=type('Process', (), dict(stdout='', stderr='failed', returncode=1))()):
                code = launcher.main(root)
            self.assertEqual(code, 1)
            with zipfile.ZipFile(root / launcher.OUTPUT) as bundle:
                self.assertEqual(json.loads(bundle.read('PART2_DIAGNOSTIC_STATUS.json'))['status'], 'FAILED')
            self.assertIn('RUN FAILED', (root / launcher.SUMMARY).read_text(encoding='utf-8-sig'))


if __name__ == '__main__':
    unittest.main()
