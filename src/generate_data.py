"""Generate FICTIONAL, reproducible financial records for educational use."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.features import RAW_FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]

def generate(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    income = np.clip(rng.lognormal(np.log(55000), .55, n), 15000, 350000)
    stress = rng.normal(0, 1, n)
    dti = np.clip(rng.beta(2.2, 5, n) + .10 * stress, .015, 1.05)
    utilization = np.clip(rng.beta(2.2, 3.2, n) + .13 * stress, .01, 1.20)
    limit = np.clip(income * rng.uniform(.6, 5, n), 10000, 1500000)
    savings = np.clip(income * rng.lognormal(.35 - .55 * stress, .8, n), 0, 2000000)
    history = rng.integers(6, 241, n)
    accounts = np.clip(rng.poisson(3.0, n) + 1, 1, 15)
    missed = np.clip(rng.poisson(np.exp(-1.7 + .6 * stress), n), 0, 9)
    late = np.minimum(rng.poisson(np.exp(-.7 + .55 * stress), n), 12-missed)
    # Random, simulated future outcome, deliberately not deterministic.
    logit = (-3.30 + 2.6*dti + 1.9*utilization + .42*late + .90*missed
             - .26*np.log1p(savings/income) - .004*history
             + .04*accounts + .35*(dti>.55)*(utilization>.75)
             + rng.normal(0,.4,n))
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1,p)
    df = pd.DataFrame({
        "record_id": [f"SIM{i+1:05d}" for i in range(n)],
        "monthly_income": np.round(income, 2),
        "monthly_debt_payment": np.round(income*dti, 2),
        "credit_balance": np.round(limit*utilization, 2),
        "credit_limit": np.round(limit, 2),
        "savings": np.round(savings, 2),
        "late_payments_12m": late,
        "missed_payments_12m": missed,
        "credit_history_months": history,
        "open_credit_accounts": accounts,
        TARGET: y,
    })
    # A small amount of synthetic missing data tests the imputation workflow.
    for col in ["monthly_income","savings","credit_balance","late_payments_12m"]:
        df.loc[rng.random(n)<.025, col] = np.nan
    return df

if __name__ == "__main__":
    target = ROOT / "data" / "synthetic_credit_history.csv"
    target.parent.mkdir(exist_ok=True)
    frame = generate()
    frame.to_csv(target, index=False)
    print(f"Saved {len(frame):,} simulated records; positive class: {frame[TARGET].mean():.1%}")
