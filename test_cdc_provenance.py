"""A02: archived CDC provenance checks, with tamper-resistant negative tests.

Uses a temporary copy of the five official input files; never modifies originals.
"""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cdc_provenance import evidence_checks

NAMES = ['DEMO_L', 'SLQ_L', 'DPQ_L', 'OCQ_L', 'BMX_L']


class CDCProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for name in NAMES:
            target = self.root / 'data/raw' / f'{name}.xpt'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / 'data/raw' / f'{name}.xpt', target)
            snapshot = self.root / 'docs/cdc' / f'{name}.htm'
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / 'docs/cdc' / f'{name}.htm', snapshot)
        for filename in ('official_download_verification.json', 'snapshot_manifest.json'):
            shutil.copyfile(ROOT / 'docs/cdc' / filename, self.root / 'docs/cdc' / filename)
        r = self.root / 'reports/phase1/source_checks'
        r.mkdir(parents=True)
        for source in (ROOT / 'reports/phase1/source_checks').glob('*.json'):
            shutil.copyfile(source, r / source.name)

    def tearDown(self):
        self.temp.cleanup()

    def check(self, control):
        matches = [r for r in evidence_checks(self.root, NAMES) if r[0] == control]
        self.assertEqual(len(matches), 1)
        return matches[0][1]

    def test_complete_evidence_is_consistent(self):
        checks = evidence_checks(self.root, NAMES)
        self.assertEqual(len(checks), 15)
        self.assertTrue(all(row[1] for row in checks), checks)

    def test_archived_url_cannot_substitute_different_server(self):
        p = self.root / 'docs/cdc/official_download_verification.json'
        data = json.loads(p.read_text())
        data[0]['url'] = 'https://example.org/DEMO_L.xpt'
        p.write_text(json.dumps(data))
        self.assertFalse(self.check('DEMO_L_CDC_archived_HTTP_evidence'))

    def test_fake_http_success_is_rejected(self):
        p = sorted((self.root / 'reports/phase1/source_checks').glob('*.json'))[-1]
        data = json.loads(p.read_text())
        data[0]['http_status'] = 404
        p.write_text(json.dumps(data))
        self.assertFalse(self.check('DEMO_L_CDC_archived_HTTP_evidence'))

    def test_wrong_cycle_codebook_is_rejected(self):
        p = self.root / 'docs/cdc/snapshot_manifest.json'
        data = json.loads(p.read_text())
        data['DEMO_L']['url'] = data['DEMO_L']['url'].replace('/Public/2021/', '/Public/2019/')
        p.write_text(json.dumps(data))
        self.assertFalse(self.check('DEMO_L_CDC_codebook_document_identity'))

    def test_tampered_download_record_detected(self):
        p = sorted((self.root / 'reports/phase1/source_checks').glob('*.json'))[-1]
        data = json.loads(p.read_text())
        data[0]['official_sha256'] = '0' * 64
        p.write_text(json.dumps(data))
        self.assertFalse(self.check('DEMO_L_CDC_archived_HTTP_evidence'))

    def test_absent_verification_evidence_is_rejected(self):
        for p in (self.root / 'reports/phase1/source_checks').glob('*.json'):
            p.unlink()
        checks = evidence_checks(self.root, NAMES)
        self.assertEqual(len(checks), 1)
        self.assertFalse(checks[0][1])

    def test_failed_later_optional_network_check_does_not_invalidate_prior_evidence(self):
        p = self.root / 'reports/phase1/source_checks/99999999_failed_network.json'
        data = [{'file': name, 'status': 'NOT_RUN', 'error': 'no network'} for name in NAMES]
        p.write_text(json.dumps(data))
        checks = evidence_checks(self.root, NAMES)
        self.assertEqual(len(checks), 15)
        self.assertTrue(all(row[1] for row in checks), checks)

    def test_missing_a_file_is_rejected(self):
        (self.root / 'data/raw/DEMO_L.xpt').unlink()
        self.assertFalse(self.check('DEMO_L_CDC_source_files'))


if __name__ == '__main__':
    unittest.main()
