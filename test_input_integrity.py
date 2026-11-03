"""A03: positive and deliberately damaged local-input integrity checks.

All mutations use temporary copies. The original NHANES files are untouched.
Only standard-library dependencies are used.
"""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_data import EXPECTED_FILES, verify_files


class InputIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.raw = self.root / 'data/raw'
        self.raw.mkdir(parents=True)
        for name in EXPECTED_FILES:
            shutil.copyfile(ROOT / 'data/raw' / name, self.raw / name)
        self.manifest = self.root / 'data/SHA256SUMS.txt'
        shutil.copyfile(ROOT / 'data/SHA256SUMS.txt', self.manifest)

    def tearDown(self):
        self.temporary.cleanup()

    def verify(self):
        output = io.StringIO()
        with redirect_stdout(output):
            passed = verify_files(self.root)
        return passed, output.getvalue()

    def test_original_five_files_pass(self):
        passed, report = self.verify()
        self.assertTrue(passed, report)
        self.assertEqual(report.count('OK '), 5)
        self.assertIn('DATA CHECK: PASSED', report)

    def test_changed_payload_byte_is_rejected(self):
        path = self.raw / 'DEMO_L.xpt'
        with path.open('r+b') as f:
            f.seek(-1, 2)
            original = f.read(1)
            f.seek(-1, 2)
            f.write(bytes([original[0] ^ 1]))
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('SHA-256 mismatch', report)

    def test_truncation_is_rejected(self):
        path = self.raw / 'SLQ_L.xpt'
        with path.open('r+b') as f:
            f.truncate(path.stat().st_size - 1)
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('invalid XPORT 80-byte record framing', report)

    def test_swapping_two_inputs_is_rejected(self):
        one = self.raw / 'SLQ_L.xpt'
        two = self.raw / 'OCQ_L.xpt'
        a, b = one.read_bytes(), two.read_bytes()
        one.write_bytes(b)
        two.write_bytes(a)
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('SHA-256 mismatch', report)

    def test_missing_input_is_rejected(self):
        (self.raw / 'BMX_L.xpt').unlink()
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('BMX_L.xpt', report)
        self.assertIn('missing=', report)

    def test_unexpected_xpt_is_rejected(self):
        (self.raw / 'EXTRA_L.xpt').write_bytes(b'not an XPT file')
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('unexpected=', report)

    def test_duplicate_manifest_entry_is_rejected(self):
        first = self.manifest.read_text().splitlines()[0]
        with self.manifest.open('a', encoding='ascii') as f:
            f.write(first + '\n')
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('duplicate entry', report)

    def test_manifest_missing_or_extra_entry_is_rejected(self):
        rows = self.manifest.read_text().splitlines()
        self.manifest.write_text('\n'.join(rows[1:])+'\n', encoding='ascii')
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('manifest file set mismatch', report)

    def test_malformed_manifest_digest_is_rejected(self):
        rows = self.manifest.read_text().splitlines()
        digest, name = rows[0].split()
        rows[0] = ('g' * 64) + '  ' + name
        self.manifest.write_text('\n'.join(rows)+'\n', encoding='ascii')
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('invalid SHA-256 digest', report)

    def test_malformed_manifest_row_is_rejected(self):
        with self.manifest.open('a', encoding='ascii') as f:
            f.write('garbage\n')
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('expected SHA256 and filename', report)

    def test_missing_manifest_is_rejected_cleanly(self):
        self.manifest.unlink()
        passed, report = self.verify()
        self.assertFalse(passed)
        self.assertIn('invalid SHA-256 manifest', report)
        self.assertIn('DATA CHECK: FAILED', report)

    def test_manifest_matches_only_if_input_bytes_match(self):
        """Consistent local manifest is necessary, not proof of CDC origin."""
        lines = self.manifest.read_text().splitlines()
        digest, filename = lines[0].split()
        path = self.raw / filename
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(payload)
        lines[0] = hashlib.sha256(payload).hexdigest() + '  ' + filename
        self.manifest.write_text('\n'.join(lines)+'\n', encoding='ascii')
        passed, report = self.verify()
        self.assertTrue(passed, report)
                                                                   
                                                                               
        archive_dir = self.root / 'docs/cdc'
        archive_dir.mkdir(parents=True)
        for item in ('official_download_verification.json', 'snapshot_manifest.json'):
            shutil.copyfile(ROOT / 'docs/cdc' / item, archive_dir / item)
        for name in EXPECTED_FILES:
            shutil.copyfile(ROOT / 'docs/cdc' / (name[:-4] + '.htm'),
                            archive_dir / (name[:-4] + '.htm'))
        source_dir = ROOT / 'reports/phase1/source_checks'
        check_dir = self.root / 'reports/phase1/source_checks'
        shutil.copytree(source_dir, check_dir)
        sys.path.insert(0, str(ROOT / 'src'))
        from cdc_provenance import evidence_checks
        checks = evidence_checks(self.root, [x[:-4] for x in sorted(EXPECTED_FILES)])
        target = filename[:-4] + '_CDC_archived_HTTP_evidence'
        self.assertFalse(next(row[1] for row in checks if row[0] == target))


if __name__ == '__main__':
    unittest.main()
