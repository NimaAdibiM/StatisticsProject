"""A04: adversarial SAS XPORT V5 structural validation (stdlib only).

Mutations operate solely on temporary copies of the genuine SLQ_L transport
file; never touch the original raw data. The decoder is intentionally scoped
for these five one-member CDC files, not all possible XPORT encodings.
"""
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from xpt_audit import read_xpt_independent

EXPECTED = {'DEMO_L': (11933, 27), 'SLQ_L': (8501, 7),
            'DPQ_L': (6337, 11), 'OCQ_L': (8501, 6),
            'BMX_L': (8860, 22)}


class XptStructuralValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'data/raw/SLQ_L.xpt').read_bytes()
        cls.nvars = int(cls.source[614:618])
        cls.obs_offset = 640 + ((cls.nvars * 140 + 79)//80)*80

    def assert_rejected(self, broken, expected_phrase=None):
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / 'SLQ_L.xpt'
            file_path.write_bytes(broken)
            with self.assertRaises(ValueError) as raised:
                read_xpt_independent(file_path, expected_member='SLQ_L')
            if expected_phrase:
                self.assertIn(expected_phrase, str(raised.exception))

    def test_all_five_real_files_are_fully_decoded(self):
        for name, (expected_rows, expected_columns) in EXPECTED.items():
            with self.subTest(file=name):
                data, descriptors, _ = read_xpt_independent(
                    ROOT/'data/raw'/f'{name}.xpt', expected_member=name)
                self.assertEqual(len(descriptors), expected_columns)
                self.assertEqual(len(data['SEQN']), expected_rows)
                self.assertEqual(len(data), expected_columns)
                self.assertEqual(len(set(data)), expected_columns)

    def test_wrong_expected_dataset_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected XPORT dataset'):
            read_xpt_independent(ROOT/'data/raw/SLQ_L.xpt', expected_member='DPQ_L')

    def test_damaged_library_header_is_rejected(self):
        b=bytearray(self.source);b[0]=0;self.assert_rejected(b,'library header')

    def test_damaged_member_header_is_rejected(self):
        b=bytearray(self.source);b[240]=0;self.assert_rejected(b,'member header')

    def test_wrong_member_name_is_rejected(self):
        b=bytearray(self.source);b[408:416]=b'WRONG   ';self.assert_rejected(b,'Unexpected XPORT dataset')

    def test_bad_sasdata_marker_is_rejected(self):
        b=bytearray(self.source);b[416:424]=b'NOTSAS  ';self.assert_rejected(b,'SASDATA')

    def test_duplicate_variable_names_are_rejected(self):
        b=bytearray(self.source);b[640+140+8:640+140+16]=b'SEQN    '
        self.assert_rejected(b,'Duplicate XPORT variable name')

    def test_inconsistent_variable_number_is_rejected(self):
        b=bytearray(self.source);b[640+140+6:640+140+8]=struct.pack('>h',99)
        self.assert_rejected(b,'descriptor sequence')

    def test_inconsistent_descriptor_offsets_are_rejected(self):
        b=bytearray(self.source);b[640+140+84:640+140+88]=struct.pack('>i',999)
        self.assert_rejected(b,'Non-contiguous descriptor offsets')

    def test_corrupted_namestr_padding_is_rejected(self):
        b=bytearray(self.source);b[640+self.nvars*140]=ord('X')
        self.assert_rejected(b,'NAMESTR padding')

    def test_corrupted_observation_header_is_rejected(self):
        b=bytearray(self.source);b[self.obs_offset+60]=ord('X')
        self.assert_rejected(b,'Malformed observation header')

    def test_truncated_byte_is_rejected(self):
        self.assert_rejected(self.source[:-1],'non-80-byte-aligned')

    def test_whole_frame_truncation_with_same_padding_is_not_called_authentic(self):
                                                                      
                                                                            
        b=self.source[:-80]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'SLQ_L.xpt';p.write_bytes(b)
            d,fields,tags=read_xpt_independent(p,expected_member='SLQ_L')
            self.assertLess(len(d['SEQN']),EXPECTED['SLQ_L'][0])

    def test_surplus_trailing_member_or_record_is_rejected(self):
        self.assert_rejected(self.source+b' '*80,'Invalid trailing bytes')

    def test_nonblank_trailing_padding_is_rejected(self):
        b=bytearray(self.source);b[-1]=ord('Z');self.assert_rejected(b,'Invalid trailing bytes')

    def test_unsupported_width_is_rejected(self):
        b=bytearray(self.source);b[640+4:640+6]=struct.pack('>h',4)
        self.assert_rejected(b,'Unsupported XPORT type/width')

    def test_invalid_variable_name_is_rejected(self):
        b=bytearray(self.source);b[640+8:640+16]=b'1BAD    '
        self.assert_rejected(b,'Invalid variable name')


if __name__ == '__main__':
    unittest.main()
