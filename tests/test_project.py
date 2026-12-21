"""Run from the project root: python -m unittest discover -s tests -v."""
import json
import unittest
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.metrics import roc_auc_score, confusion_matrix
from src.features import engineer_features, RAW_FEATURES, TARGET
from src.generate_data import generate
from app import predict, EVALUATION

ROOT=Path(__file__).resolve().parents[1]
PROFILE={"monthly_income":65000,"monthly_debt_payment":15000,"credit_balance":35000,
         "credit_limit":100000,"savings":80000,"late_payments_12m":1,"missed_payments_12m":0,
         "credit_history_months":72,"open_credit_accounts":3}

class ProjectTests(unittest.TestCase):
    def test_reproducible_data(self):
        a=generate(100,42);b=generate(100,42)
        assert_frame_equal(a,b)
        self.assertEqual(len(a),100)
        self.assertTrue(a.record_id.is_unique)
        self.assertTrue(set(a[TARGET]).issubset({0,1}))
    def test_ratios(self):
        row=engineer_features(pd.DataFrame([PROFILE])).iloc[0]
        self.assertAlmostEqual(row.debt_to_income,15000/65000)
        self.assertAlmostEqual(row.credit_utilization,.35)
        self.assertAlmostEqual(row.credit_history_years,6)
        self.assertAlmostEqual(row.payment_issue_rate,1/12)
        self.assertNotIn(TARGET,row.index)
    def test_zero_denominator(self):
        row=engineer_features(pd.DataFrame([{**PROFILE,"monthly_income":0}])).iloc[0]
        self.assertTrue(pd.isna(row.debt_to_income))
    def test_prediction(self):
        r=predict(PROFILE)
        self.assertGreaterEqual(r["probability"],0)
        self.assertLessEqual(r["probability"],1)
        self.assertEqual(r["classification"],int(r["probability"]>=r["threshold"]))
        self.assertFalse(r["out_of_range"])
    def test_input_rejection(self):
        for bad in ({**PROFILE,"monthly_income":0},{**PROFILE,"monthly_income":True},
                    {**PROFILE,"credit_balance":float("nan")},{**PROFILE,"late_payments_12m":13},
                    {**PROFILE,"late_payments_12m":8,"missed_payments_12m":6},
                    {**PROFILE,"open_credit_accounts":1.5},
                    {**PROFILE,"extra":3}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):predict(bad)
    def test_outside_range_warning(self):
        self.assertTrue(predict({**PROFILE,"monthly_income":1})["out_of_range"])
    def test_metrics_reproduction(self):
        metrics=EVALUATION
        selected=next(m for m in metrics["models"] if m["selected"])
        self.assertEqual(selected["cv_roc_auc"],max(m["cv_roc_auc"] for m in metrics["models"]))
        data=pd.read_csv(ROOT/"outputs"/"test_predictions.csv")
        self.assertEqual(len(data),metrics["test_records"])
        self.assertAlmostEqual(roc_auc_score(data.actual,data.probability),selected["roc_auc"])
        self.assertEqual(confusion_matrix(data.actual,data.prediction).tolist(),metrics["confusion_matrix"])

if __name__=="__main__": unittest.main()
