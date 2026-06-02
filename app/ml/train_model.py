import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error

from app.data.data_processor import DataProcessor


FEATURE_COLS = [
    "cagr_3y",
    "volatility",
    "sharpe",
    "drawdown",
    "calmar_ratio",
    "risk_adjusted_sharpe",
]


def build_dataset() -> pd.DataFrame:
    """
    Fetch metrics for all eligible schemes and build a training DataFrame.

    Label  : cagr_1y  (1-year forward return — what we want to predict)
    Features: 3Y metrics + two derived ratios

    Improvements over original:
    - Added calmar_ratio and risk_adjusted_sharpe as features
    - Outlier removal: labels beyond ±3 std devs are dropped
    - Progress logging every 50 schemes
    """
    processor = DataProcessor()
    schemes = processor.get_eligible_schemes()
    data = []

    print(f"Found {len(schemes)} schemes. Building dataset...")

    for i, code in enumerate(schemes):
        metrics = processor.enrich_scheme_with_metrics(code, "3Y")
        if not metrics:
            continue

        label = metrics.get("cagr_1y")
        if label is None:
            continue

        cagr_3y    = metrics.get("cagr_3y") or 0.0
        volatility = metrics.get("volatility") or 0.0
        sharpe     = metrics.get("sharpe_ratio") or 0.0
        drawdown   = metrics.get("max_drawdown") or 0.0

        
        calmar_ratio         = cagr_3y / abs(drawdown) if drawdown != 0 else 0.0
        risk_adjusted_sharpe = sharpe / (1.0 + volatility / 100.0)

        data.append({
            "cagr_3y":              cagr_3y,
            "volatility":           volatility,
            "sharpe":               sharpe,
            "drawdown":             drawdown,
            "calmar_ratio":         calmar_ratio,
            "risk_adjusted_sharpe": risk_adjusted_sharpe,
            "label":                label,
        })

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(schemes)}, {len(data)} valid so far...")

    print(f"Raw dataset: {len(data)} samples")

    df = pd.DataFrame(data).dropna()

    
    mean = df["label"].mean()
    std  = df["label"].std()
    before = len(df)
    df = df[np.abs(df["label"] - mean) <= 3 * std]
    print(f"After outlier removal: {len(df)} samples (dropped {before - len(df)})")

    return df


def train():
    df = build_dataset()

    if df.empty:
        print("ERROR: No data collected. Check your DataProcessor / AMFI connection.")
        return

    X = df[FEATURE_COLS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=42,
        verbosity=0,
    )

    
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=5,
        scoring="neg_root_mean_squared_error",
    )
    print(f"CV RMSE : {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    print(f"Test RMSE : {rmse:.4f}")

    
    importance = dict(zip(FEATURE_COLS, model.feature_importances_))
    print("\nFeature importances:")
    for feat, score in sorted(importance.items(), key=lambda x: -x[1]):
        print(f"  {feat:<25} {score:.4f}")

    
    save_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ml_model.pkl"
    )
    with open(save_path, "wb") as f:
        pickle.dump(model, f)

    print(f"\n✅ Model saved → {save_path}")


if __name__ == "__main__":
    train()