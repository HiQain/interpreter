from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_medical_translation as ev

class MedicalBenchmarkFoundationTests(unittest.TestCase):
    def test_dataset_schema_and_balance(self):
        dataset = Path(__file__).resolve().parents[2] / 'docs/evaluation/synthetic_medical_mt_seed.json'
        cases = ev.validate_cases(json.loads(dataset.read_text(encoding='utf-8')))
        self.assertEqual(len(cases), 20)
        self.assertEqual({v['direction'] for v in cases}, {'ur-en', 'en-ur'})
        self.assertTrue(all(v['review_status']=='synthetic_unreviewed' for v in cases))

    def test_duplicate_rejected(self):
        item = {'id':'abc', 'direction':'ur-en', 'source':'x', 'reference':'y', 'critical':['negation'], 'review_status':'synthetic_unreviewed'}
        with self.assertRaises(ValueError):
            ev.validate_cases([item, item])

    def test_unknown_status_rejected(self):
        item = {'id':'abc', 'direction':'ur-en', 'source':'x', 'reference':'y', 'critical':['negation'], 'review_status':'clinically_approved'}
        with self.assertRaises(ValueError):
            ev.validate_cases([item])

    def test_real_backend_interface_adapter(self):
        class FakeBackend:
            def __call__(self, *, text, source_language, target_language):
                self.args = (text, source_language, target_language)
                return 'ok'
        model = FakeBackend()
        output = ev.invoke_translation(model, {'source':'Hello', 'direction':'en-ur'})
        self.assertEqual(output, 'ok')
        self.assertEqual(model.args, ('Hello','eng_Latn','urd_Arab'))

    def test_no_claim_of_clinical_accuracy(self):
        score = ev.score_translation('not allergic', 'allergic')
        self.assertTrue(score['nonempty'])
        self.assertNotIn('clinical_accuracy', score)
        self.assertNotIn('safety_pass', score)

if __name__ == '__main__':
    unittest.main()
