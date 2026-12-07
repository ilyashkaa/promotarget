import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import load_model, prepare_features, rank_customers


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = ROOT / "artifacts"
        cls.model, cls.metadata = load_model(cls.directory)
        cls.demo = pd.read_csv(cls.directory / "demo_features.csv")

    def test_predictions_match_notebook(self):
        ranked = rank_customers(self.demo, self.model, self.metadata)
        expected = pd.read_csv(self.directory / "test_predictions.csv")
        expected = expected[expected.snapshot_date.eq(self.metadata["demo_snapshot_date"])]
        comparison = ranked.merge(expected, on="customer_id", validate="one_to_one")
        self.assertEqual(len(comparison), len(self.demo))
        np.testing.assert_allclose(comparison.purchase_probability, comparison.cb_extended, atol=1e-10, rtol=1e-8)
        self.assertTrue(ranked.purchase_probability.is_monotonic_decreasing)
        self.assertEqual(ranked['rank'].iloc[-1], len(self.demo))

    def test_tie_breaking_is_reproducible(self):
        a = rank_customers(self.demo, self.model, self.metadata)
        b = rank_customers(self.demo.sample(frac=1, random_state=99), self.model, self.metadata)
        self.assertListEqual(a.customer_id.tolist(), b.customer_id.tolist())

    def test_missing_interval(self):
        data = prepare_features(self.demo, self.metadata)
        self.assertTrue(data.recency_to_avg_gap.isna().eq(data.avg_days_between_purchases.isna()).all())
        self.assertTrue(data.has_repeat_purchase.eq(data.total_purchase_days.gt(1)).all())

    def test_reject_missing_columns(self):
        with self.assertRaises(ValueError):
            prepare_features(self.demo.drop(columns='recency_days'), self.metadata)

    def test_reject_duplicate_customer(self):
        with self.assertRaises(ValueError):
            prepare_features(pd.concat([self.demo, self.demo.iloc[:1]]), self.metadata)

    def test_reject_bad_interval(self):
        invalid = self.demo.copy()
        invalid['avg_days_between_purchases'] = 0
        with self.assertRaises(ValueError):
            prepare_features(invalid, self.metadata)

    def test_reject_multiple_snapshots(self):
        invalid = self.demo.copy()
        invalid.loc[0, 'snapshot_date'] = '2011-10-01'
        with self.assertRaises(ValueError):
            prepare_features(invalid, self.metadata)

    def test_reject_infinite_feature(self):
        invalid = self.demo.copy()
        invalid['monetary_90d'] = np.inf
        with self.assertRaises(ValueError):
            prepare_features(invalid, self.metadata)


if __name__ == '__main__':
    unittest.main()
