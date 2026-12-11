import random
import unittest

from pg_vl_training.evaluation import Observation, compare, edit_distance, score_output, summarize


def reference_edit_distance(source, target):
    previous = list(range(len(target) + 1))
    for i, lchar in enumerate(source, start=1):
        current = [i]
        for j, rchar in enumerate(target, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (lchar != rchar)))
        previous = current
    return previous[-1]


class EvaluationMetricsTests(unittest.TestCase):
    def test_bit_vector_matches_definition_on_mixed_unicode(self):
        generator = random.Random(42)
        for _ in range(400):
            source, target = (
                "".join(generator.choices("發票€中⛵ABCabc\n", k=generator.randrange(128)))
                for _ in range(2)
            )
            self.assertEqual(edit_distance(source, target), reference_edit_distance(source, target))

    def test_structured_outputs_are_checked_without_coercing_values(self):
        correct = score_output('{"total":"人民币100元","paid":true}', ' { "paid": true, "total": "人民币100元" } ', 7, False)
        self.assertTrue(correct.json_valid)
        self.assertTrue(correct.json_exact)
        self.assertEqual(correct.json_correct_fields, 2)
        self.assertFalse(correct.exact)
        wrong = score_output('{"paid":true}', '{"paid":1,"unexpected":2}', 7, True)
        self.assertTrue(wrong.json_valid)
        self.assertFalse(wrong.json_exact)
        self.assertEqual(wrong.json_correct_fields, 0)
        self.assertEqual(wrong.json_unexpected_fields, 1)
        for malformed in ('{"paid":true,"paid":true}', '{"paid":NaN}', '{"paid":1e1000}', '"true"', '[]'):
            self.assertFalse(score_output('{"paid":true}', malformed, 7, True).json_valid)
        self.assertTrue(score_output("e\u0301", "é", 1, False).exact)

    def test_paired_result_uses_token_counts_and_sample_alignment(self):
        correct = score_output("42", "42", 2, False)
        wrong = score_output("42", "43", 2, False)
        left = [Observation("a", "g", 3, 6.0, wrong), Observation("b", "h", 1, 1.0, correct)]
        right = [Observation("a", "g", 3, 3.0, correct), Observation("b", "h", 1, 2.0, wrong)]
        self.assertAlmostEqual(summarize(left)["response_nll_per_token"], 1.75)
        pair = compare(left, right)
        self.assertAlmostEqual(pair["response_nll_candidate_minus_reference"], -0.5)
        self.assertEqual(pair["lower_nll_groups"], 1)
        self.assertEqual(pair["higher_nll_groups"], 1)
        self.assertEqual(pair["generation"]["text_exact_improvements"], 1)
        self.assertEqual(pair["generation"]["text_exact_regressions"], 1)
        with self.assertRaisesRegex(ValueError, "aligned row and token counts"):
            compare(left, list(reversed(right)))
        with self.assertRaisesRegex(ValueError, "same nonempty split"):
            compare([], [])


if __name__ == "__main__":
    unittest.main()
