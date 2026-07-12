from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ml_learning import classification_metrics, load_dataset, regression_metrics


class ProjectSmokeTests(unittest.TestCase):
    def test_expected_datasets_are_nonempty(self) -> None:
        expected = {
            "housing.csv",
            "customer_churn.csv",
            "iris.csv",
            "customer_segments.csv",
            "monthly_sales.csv",
            "market_basket.csv",
        }
        self.assertEqual(expected, {path.name for path in (ROOT / "data").glob("*.csv")})
        for filename in expected:
            frame = load_dataset(filename, ROOT)
            self.assertIsInstance(frame, pd.DataFrame)
            self.assertFalse(frame.empty)

    def test_metric_helpers(self) -> None:
        self.assertAlmostEqual(regression_metrics([1, 2], [1, 2])["RMSE"], 0.0)
        metrics = classification_metrics([0, 1], [0, 1], [0.1, 0.9])
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
