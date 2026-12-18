import unittest

from evaluate import demo, evaluate


class EvaluationTests(unittest.TestCase):
    def test_same_holdout_for_all_models(self):
        scores = evaluate(demo())
        self.assertEqual(len(scores.drop_duplicates(["model", "pca"])), 8)
        self.assertTrue((scores[["tn", "fp", "fn", "tp"]].sum(axis=1) == 200).all())
        self.assertEqual((scores.tp + scores.fn).nunique(), 1)
        self.assertTrue((scores.recall == scores.tp / (scores.tp + scores.fn)).all())

    def test_single_class(self):
        with self.assertRaises(ValueError):
            evaluate(demo().assign(stroke=0))
