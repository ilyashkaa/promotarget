import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from inference import load_model, rank_customers
from simulator import simulate_customer


class SimulatorTest(unittest.TestCase):
    def test_window_boundaries(self):
        frame, history = simulate_customer('2011-11-01', 30, 60, 60, 1, 2, 100, 4, 20)
        row = frame.iloc[0]
        self.assertEqual(history.days_ago.tolist(), [90, 30])
        self.assertEqual(row.frequency_30d, 2)
        self.assertEqual(row.frequency_90d, 4)
        self.assertEqual(row.quantity_90d, 16)
        self.assertEqual(row.unique_products_90d, 16)
        self.assertEqual(row.avg_days_between_purchases, 60)
        self.assertEqual(row.monetary_30d, 200)
        self.assertEqual(row.monetary_90d, 400)

    def test_single_purchase_day(self):
        frame, _ = simulate_customer('2011-11-01', 91, 0, 20, 1, 3, 100, 4, 20)
        row = frame.iloc[0]
        self.assertEqual(row.total_purchase_days, 1)
        self.assertEqual(row.total_orders, 3)
        self.assertTrue(pd.isna(row.avg_days_between_purchases))
        self.assertEqual(row.customer_age_days, 91)
        self.assertEqual(row.frequency_90d, 0)
        self.assertEqual(row.unique_products_90d, 0)

    def test_synthetic_profiles_score(self):
        model, metadata = load_model(Path(__file__).resolve().parents[1] / 'artifacts')
        for recency in (1, 30, 31, 90, 91, 360):
            for span in (0, 1, 180, 340):
                for pattern in (0.4, 1, 2.5):
                    frame, history = simulate_customer('2011-11-01', recency, span, 20, pattern, 2, 250, 40, 30)
                    row = frame.iloc[0]
                    self.assertEqual(history.days_ago.nunique(), len(history))
                    self.assertEqual(history.days_ago.min(), recency)
                    self.assertEqual(history.days_ago.max(), recency + span)
                    self.assertLessEqual(row.frequency_30d, row.frequency_90d)
                    self.assertLessEqual(row.frequency_90d, row.total_orders)
                    self.assertLessEqual(row.unique_products_90d, row.quantity_90d)
                    score = rank_customers(frame, model, metadata).purchase_probability.iloc[0]
                    self.assertTrue(np.isfinite(score) and 0 <= score <= 1)


if __name__ == '__main__':
    unittest.main()
