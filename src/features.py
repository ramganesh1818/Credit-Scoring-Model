"""Shared feature engineering for training and inference."""
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "monthly_income", "monthly_debt_payment", "credit_balance", "credit_limit",
    "savings", "late_payments_12m", "missed_payments_12m",
    "credit_history_months", "open_credit_accounts",
]

ENGINEERED_FEATURES = [
    "debt_to_income", "credit_utilization", "savings_to_income",
    "payment_issue_rate", "credit_history_years",
]

TARGET = "delinquent_next_12m"

def engineer_features(frame):
    """No target or future information is used. Zero denominators are missing."""
    x = frame.loc[:, RAW_FEATURES].copy().apply(pd.to_numeric, errors="coerce")
    income = x["monthly_income"].replace(0, np.nan)
    limit = x["credit_limit"].replace(0, np.nan)
    x["debt_to_income"] = x["monthly_debt_payment"] / income
    x["credit_utilization"] = x["credit_balance"] / limit
    x["savings_to_income"] = x["savings"] / income
    x["payment_issue_rate"] = (x["late_payments_12m"] + x["missed_payments_12m"]) / 12
    x["credit_history_years"] = x["credit_history_months"] / 12
    return x.replace([np.inf, -np.inf], np.nan)
