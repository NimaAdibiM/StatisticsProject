"""A06 evidence integrity and negative tests; no pyreadstat or network required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from reproducibility import capture_environment, record_report_artifacts, verify_run
from run_tests import new_test_result_dir


class ReproducibilityTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        self.run_id = 'accepted_01'
        self.report = self.root / 'reports/phase1/preparation' / self.run_id
        self.report.mkdir(parents=True)
        for folder in ('src', 'tests', 'scripts', 'docs/cdc', 'data/raw', 'data/processed/accepted_01'):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        (self.root / 'src/prepare.py').write_text('def f(): return 5\n')
        (self.root / 'tests/test_example.py').write_text('assert True\n')
        (self.root / 'requirements.txt').write_text('numpy>=2\n')
        (self.root / 'data/SHA256SUMS.txt').write_text('fixture manifest\n')
        (self.root / 'docs/cdc/DEMO_L.htm').write_text('fixture codebook')
        for name in ('DEMO_L', 'SLQ_L', 'DPQ_L', 'OCQ_L', 'BMX_L'):
            (self.root / 'data/raw' / (name + '.xpt')).write_bytes(name.encode())
        self.output = self.root / 'data/processed/accepted_01/test.csv'
        self.output.write_text('a\n1\n')
        self.make_complete_run()

    def make_complete_run(self):
        from reproducibility import digest
        env = capture_environment(self.root, self.run_id, command=['python', 'src/phase1_prepare.py', '--run-id', self.run_id])
        (self.report / 'environment.json').write_text(json.dumps(env))
        (self.report / 'checks.csv').write_text('status,control\nPASS,fixture\n')
        summary = {'status': 'PASS', 'prepared': [dict(path=str(self.output.relative_to(self.root)), bytes=self.output.stat().st_size, sha256=digest(self.output))]}
        (self.report / 'summary.json').write_text(json.dumps(summary))
        (self.report / 'report_artifacts.json').write_text(json.dumps(record_report_artifacts(self.root, self.report)))
        pointer = self.root / 'reports/phase1/preparation/latest.json'
        pointer.write_text(json.dumps({'run_id': self.run_id, 'report': str(self.report.relative_to(self.root))}))

    def test_positive_exact_snapshot(self):
        self.assertEqual(verify_run(self.root), [])

    def test_windows_backslash_paths_in_successful_summary(self):
        summary_file = self.report / 'summary.json'
        summary = json.loads(summary_file.read_text())
        summary['prepared'][0]['path'] = summary['prepared'][0]['path'].replace('/', '\\')
        summary_file.write_text(json.dumps(summary))
        (self.report / 'report_artifacts.json').unlink()
        (self.report / 'report_artifacts.json').write_text(json.dumps(record_report_artifacts(self.root, self.report)))
        self.assertEqual(verify_run(self.root), [])

    def test_windows_backslash_paths_still_detect_tampered_output(self):
        summary_file = self.report / 'summary.json'
        summary = json.loads(summary_file.read_text())
        summary['prepared'][0]['path'] = summary['prepared'][0]['path'].replace('/', '\\')
        summary_file.write_text(json.dumps(summary))
        (self.report / 'report_artifacts.json').unlink()
        (self.report / 'report_artifacts.json').write_text(json.dumps(record_report_artifacts(self.root, self.report)))
        self.output.write_text('changed data')
        self.assertTrue(any('processed output missing or changed' in e for e in verify_run(self.root)))

    def test_windows_absolute_path_not_accepted(self):
        summary_file = self.report / 'summary.json'
        summary = json.loads(summary_file.read_text())
        summary['prepared'][0]['path'] = 'C:\\other\\bad.csv'
        summary_file.write_text(json.dumps(summary))
        (self.report / 'report_artifacts.json').unlink()
        (self.report / 'report_artifacts.json').write_text(json.dumps(record_report_artifacts(self.root, self.report)))
        self.assertTrue(any('processed output missing or changed' in e for e in verify_run(self.root)))

    def test_backslash_parent_traversal_not_accepted(self):
        summary_file = self.report / 'summary.json'
        summary = json.loads(summary_file.read_text())
        summary['prepared'][0]['path'] = 'data\\processed\\..\\outside.csv'
        summary_file.write_text(json.dumps(summary))
        (self.report / 'report_artifacts.json').unlink()
        (self.report / 'report_artifacts.json').write_text(json.dumps(record_report_artifacts(self.root, self.report)))
        self.assertTrue(any('processed output missing or changed' in e for e in verify_run(self.root)))

    def test_rerunning_verifier_does_not_mutate_report(self):
        before = [(p.name, p.read_bytes()) for p in self.report.iterdir()]
        self.assertEqual(verify_run(self.root), [])
        self.assertEqual(before, [(p.name, p.read_bytes()) for p in self.report.iterdir()])

    def test_modified_source_detected(self):
        (self.root / 'src/prepare.py').write_text('def f(): return 6\n')
        self.assertTrue(any('code/config: changed src/prepare.py' in e for e in verify_run(self.root)))
        self.assertEqual(verify_run(self.root, check_current=False), [])

    def test_added_unrecorded_code_file_detected(self):
        (self.root / 'src/new_algorithm.py').write_text('x = 1\n')
        self.assertTrue(any('code/config: file set differs' in e for e in verify_run(self.root)))

    def test_added_unrecorded_processed_file_detected(self):
        (self.output.parent / 'extra.csv').write_text('x\n')
        self.assertTrue(any('processed output file set differs' in e for e in verify_run(self.root)))

    def test_modified_raw_input_detected(self):
        (self.root / 'data/raw/DEMO_L.xpt').write_bytes(b'changed')
        self.assertTrue(any('raw input: changed data/raw/DEMO_L.xpt' in e for e in verify_run(self.root)))

    def test_modified_prepared_output_detected(self):
        self.output.write_text('a\n2\n')
        self.assertTrue(any('processed output missing or changed' in e for e in verify_run(self.root)))

    def test_modified_report_detected(self):
        (self.report / 'checks.csv').write_text('status,control\nFAIL,fixture\n')
        self.assertTrue(any('report: changed' in e for e in verify_run(self.root)))

    def test_added_unrecorded_report_detected(self):
        (self.report / 'tests.txt').write_text('late check')
        self.assertTrue(any('report file set differs' in e for e in verify_run(self.root)))

    def test_report_manifest_missing_not_success(self):
        (self.report / 'report_artifacts.json').unlink()
        self.assertTrue(any('incomplete provenance' in e for e in verify_run(self.root)))

    def test_failed_run_not_success(self):
        p = self.report / 'summary.json'; obj = json.loads(p.read_text()); obj['status'] = 'FAIL'; p.write_text(json.dumps(obj))
        self.assertTrue(any('completed success' in e for e in verify_run(self.root)))

    def test_package_version_difference_detected(self):
        p = self.report / 'environment.json'; obj = json.loads(p.read_text()); obj['packages']['numpy'] = '0.fake'; p.write_text(json.dumps(obj))
        self.assertTrue(any('package version differs: numpy' in e for e in verify_run(self.root)))

    def test_legacy_report_is_not_false_green(self):
        (self.report / 'report_artifacts.json').unlink()
        p = self.report / 'environment.json'; obj = json.loads(p.read_text()); obj.pop('schema_version'); p.write_text(json.dumps(obj))
        self.assertNotEqual(verify_run(self.root), [])

    def test_bad_run_id_rejected(self):
        self.assertEqual(verify_run(self.root, '../traversal'), ['invalid run ID'])
        self.assertEqual(verify_run(self.root, '..\\traversal'), ['invalid run ID'])

    def test_new_test_run_is_separate_and_unique(self):
        before = (self.report / 'checks.csv').read_bytes()
        a = new_test_result_dir(self.root, 'tests_foo')
        self.assertNotEqual(a, self.report)
        self.assertTrue(a.is_dir())
        with self.assertRaises(FileExistsError):
            new_test_result_dir(self.root, 'tests_foo')
        self.assertEqual(before, (self.report / 'checks.csv').read_bytes())

    def test_detects_untouched_historical_work_report_as_legacy(self):
        old = ROOT / 'reports/phase1/preparation/delivery_20261103'
        if old.is_dir():
            self.assertFalse((old / 'report_artifacts.json').exists())
            self.assertNotEqual(verify_run(ROOT, 'delivery_20261103', check_current=False), [])


if __name__ == '__main__':
    unittest.main()
