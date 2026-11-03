"""B03 independent official release inventory and adversarial codebook tests."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cdc_codebook import parse_codebook
from codebook_schema import compare_codebook_schema
from xpt_audit import read_xpt_independent

FILES=('DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L')


def real(name):
    b=parse_codebook(ROOT/'docs/cdc'/f'{name}.htm')
    fields=read_xpt_independent(ROOT/'data/raw'/f'{name}.xpt',expected_member=name)[1]
    return b,[x['name'] for x in fields]


class CodebookSchemaB03Tests(unittest.TestCase):
    def test_full_official_codebook_to_xpt_inventory_five_files(self):
        for name in FILES:
            with self.subTest(file=name):
                book,columns=real(name)
                check=compare_codebook_schema(name,columns,book)
                self.assertTrue(check['ok'],check['problems'])
                self.assertEqual(check['expected_published'],columns)
                self.assertTrue(check['order_matches'])
                self.assertEqual(len(check['rows']),len(book))

    def test_documented_routing_item_OCQ200_not_in_xpt(self):
        book,columns=real('OCQ_L')
        self.assertNotIn('OCQ200',columns)
        self.assertIn('OCQ200',book)
        check=compare_codebook_schema('OCQ_L',columns,book)
        self.assertEqual(check['documentation_only'],['OCQ200'])
        row=next(r for r in check['rows'] if r['variable']=='OCQ200')
        self.assertEqual(row['role'],'documentation_only_check_item')
        self.assertFalse(row['present_in_xpt'])
        self.assertFalse(row['has_codebook_frequency'])

    def test_SEQN_has_no_frequency_but_is_released_column(self):
        book,columns=real('DPQ_L')
        self.assertEqual(book['SEQN']['frequencies'],[])
        self.assertTrue(compare_codebook_schema('DPQ_L',columns,book)['ok'])

    def test_parser_rejects_duplicate_variable_heading(self):
        original=(ROOT/'docs/cdc/DPQ_L.htm').read_text(encoding='utf-8')
                                                                    
        duplicated=original+'\n<h3 class="vartitle" id="DPQ010">DPQ010 - duplicate</h3>\n'
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'DPQ_L.htm';path.write_text(duplicated,encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Duplicate CDC variable section'):
                parse_codebook(path)

    def test_parser_rejects_inconsistent_embedded_variable_name(self):
        original=(ROOT/'docs/cdc/DPQ_L.htm').read_text(encoding='utf-8')
        altered=original.replace('<dd class="info">DPQ010</dd>',
                                 '<dd class="info">DPQ020</dd>',1)
        self.assertNotEqual(original,altered)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'DPQ_L.htm';path.write_text(altered,encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'inconsistent Variable Name'):
                parse_codebook(path)

    def test_parser_rejects_missing_embedded_variable_name(self):
        original=(ROOT/'docs/cdc/DPQ_L.htm').read_text(encoding='utf-8')
        altered=original.replace('<dd class="info">DPQ010</dd>',
                                 '<dd class="info"></dd>',1)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'DPQ_L.htm';path.write_text(altered,encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'inconsistent Variable Name'):
                parse_codebook(path)

    def test_missing_published_column_is_rejected(self):
        book,columns=real('SLQ_L')
        self.assertFalse(compare_codebook_schema('SLQ_L',[c for c in columns if c!='SLQ330'],book)['ok'])

    def test_extra_unlisted_xpt_column_is_rejected(self):
        book,columns=real('SLQ_L')
        self.assertFalse(compare_codebook_schema('SLQ_L',columns+['NOT_IN_CDC'],book)['ok'])

    def test_document_only_check_item_missing_is_rejected(self):
        book,columns=real('OCQ_L');book.pop('OCQ200')
        self.assertFalse(compare_codebook_schema('OCQ_L',columns,book)['ok'])

    def test_unexpected_document_only_section_is_rejected(self):
        book,columns=real('DPQ_L')
        book['DPQ777']={'info':{'Variable Name':'DPQ777','English Text':'CHECK ITEM'},'frequencies':[]}
        self.assertFalse(compare_codebook_schema('DPQ_L',columns,book)['ok'])

    def test_check_item_misclassified_as_released_is_rejected(self):
        book,columns=real('OCQ_L')
        self.assertFalse(compare_codebook_schema('OCQ_L',columns+['OCQ200'],book)['ok'])

    def test_malformed_check_item_description_is_rejected(self):
        book,columns=real('OCQ_L')
        book['OCQ200']['info']['English Instructions']='Former questionnaire item'
        self.assertFalse(compare_codebook_schema('OCQ_L',columns,book)['ok'])

    def test_missing_label_on_published_variable_is_rejected(self):
        book,columns=real('DEMO_L')
        book['RIDAGEYR']['info'].pop('SAS Label')
        self.assertFalse(compare_codebook_schema('DEMO_L',columns,book)['ok'])

    def test_reordering_html_does_not_falsely_fail_content_match(self):
        book,columns=real('DPQ_L')
        names=list(book)
        reordered={k:book[k] for k in reversed(names)}
        check=compare_codebook_schema('DPQ_L',columns,reordered)
        self.assertTrue(check['ok'])
        self.assertFalse(check['order_matches'])

    def test_duplicate_xpt_schema_names_are_rejected(self):
        book,columns=real('SLQ_L')
        with self.assertRaisesRegex(ValueError,'duplicate XPT columns'):
            compare_codebook_schema('SLQ_L',columns+[columns[0]],book)


if __name__=='__main__':unittest.main()
