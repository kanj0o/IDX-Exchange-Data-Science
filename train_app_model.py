"""
train_app_model.py  --  Week 9 helper: train the model that app.py serves.

Trains a LightGBM model on the four inputs the app exposes (LivingArea,
BedroomsTotal, BathroomsTotalInteger, LotSizeSquareFeet) and saves one joblib
artifact: models/avm_app_model.joblib

Follows the project's AVM best practices:
  * chronological split  (train window -> validation month -> test month)
  * ClosePrice outlier thresholds (0.5th / 99.5th pct) learned on TRAIN only,
    then frozen and applied unchanged to validation and test
  * validation month used for early stopping, test month touched once
  * Linear Regression baseline reported next to the LightGBM model
  * fixed seed, row counts logged at every step

Usage (from the repo root, after running 02_preprocessing.ipynb):
    python train_app_model.py
    python train_app_model.py --test-month 2026-10 --val-month 2026-09 --train-months 24
"""
import argparse
import json
import platform
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore", message=".*eval_set.*")  # same filter as notebook 05

SEED = 42
TARGET = "ClosePrice"
FEATURES = ["LivingArea", "BedroomsTotal", "BathroomsTotalInteger", "LotSizeSquareFeet"]
REQUIRED = ["LivingArea", "BedroomsTotal", "BathroomsTotalInteger"]  # lot size may stay NaN
MAX_TREES, EARLY_STOP = 1500, 100


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(ape.mean() * 100),
        "MdAPE_%": float(np.median(ape) * 100),
        "MAE_$": float(mean_absolute_error(y_true, y_pred)),
    }


DEFAULT_PARAMS = {"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 50,
                  "colsample_bytree": 1.0, "subsample": 1.0, "reg_lambda": 1.0,
                  "log_target": True}


def load_lgbm_params(path, key=None):
    """Reuse the LightGBM params saved by notebook 05 (no re-tuning). Falls back to defaults."""
    p = Path(path)
    if not p.exists():
        print(f"{path} not found -> using default LightGBM params (no tuning)")
        return dict(DEFAULT_PARAMS), "defaults"
    saved = json.loads(p.read_text())
    saved.pop("_meta", None)
    if key is None:
        cands = [k for k in saved if k.endswith("_LightGBM")]
        if not cands:
            raise SystemExit(f"No *_LightGBM entry in {path}; keys: {list(saved)}")
        key = max(cands, key=lambda k: int(k.split("m_")[0]))
    params = dict(saved[key])
    print(f"Using saved LightGBM params '{key}' from {path}: {params}")
    return params, f"{path}:{key}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sold/cleaned_model_input.csv",
                    help="output of 02_preprocessing.ipynb")
    ap.add_argument("--test-month", default="2026-10")
    ap.add_argument("--val-month", default="2026-09")
    ap.add_argument("--train-months", type=int, default=24)
    ap.add_argument("--params", default="gbm_grid_best_params.json",
                    help="saved grid-search results from 05_advanced_models.ipynb")
    ap.add_argument("--params-key", default=None,
                    help="key inside the params file (default: <N>m_LightGBM for the largest N)")
    ap.add_argument("--out", default="models/avm_app_model.joblib")
    args = ap.parse_args()

    test_m = pd.Period(args.test_month, freq="M")
    val_m = pd.Period(args.val_month, freq="M")
    if not val_m < test_m:
        raise SystemExit("--val-month must be earlier than --test-month")
    train_months = pd.period_range(end=val_m - 1, periods=args.train_months, freq="M")

    # ---- load ------------------------------------------------------------
    df = pd.read_csv(args.data, usecols=FEATURES + [TARGET, "file_month"])
    df["file_month"] = pd.PeriodIndex(df["file_month"], freq="M")
    print(f"Loaded {len(df):,} rows from {args.data}")

    # ---- drop rows the app could never be asked about ---------------------
    n0 = len(df)
    df = df.dropna(subset=REQUIRED + [TARGET])
    df = df[(df[TARGET] > 0) & (df["LivingArea"] > 0)]
    print(f"Dropped {n0 - len(df):,} rows missing LivingArea/beds/baths/price "
          f"({(n0 - len(df)) / n0:.2%}) -> {len(df):,}")

    # ---- chronological split ----------------------------------------------
    available = set(df["file_month"].unique())
    for name, m in [("test", test_m), ("validation", val_m)]:
        if m not in available:
            raise SystemExit(f"No data for {name} month {m}")
    gaps = [str(m) for m in train_months if m not in available]
    if gaps:
        raise SystemExit(f"Missing training months {gaps}; try a smaller --train-months")

    train = df[df["file_month"].isin(train_months)].copy()
    val = df[df["file_month"] == val_m].copy()
    test = df[df["file_month"] == test_m].copy()
    print(f"Train {train_months[0]}..{train_months[-1]}: {len(train):,} | "
          f"Val {val_m}: {len(val):,} | Test {test_m}: {len(test):,}")

    # ---- outlier thresholds: learned on train only, frozen -----------------
    lo, hi = train[TARGET].quantile([0.005, 0.995])
    filtered = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        keep = part[TARGET].between(lo, hi)
        print(f"  {name:5} price filter [{lo:,.0f}, {hi:,.0f}] removes "
              f"{(~keep).sum():,} rows ({(~keep).mean():.2%})")
        filtered[name] = part[keep]
    train, val, test = filtered["train"], filtered["val"], filtered["test"]

    # ---- baseline: Linear Regression (lot size median-filled from TRAIN) ----
    lot_median = float(train["LotSizeSquareFeet"].median())
    fill = lambda X: X.fillna({"LotSizeSquareFeet": lot_median})
    lr = LinearRegression().fit(fill(train[FEATURES]), train[TARGET])
    lr_test = regression_metrics(test[TARGET], lr.predict(fill(test[FEATURES])))

    # ---- LightGBM using the saved (already tuned) parameters ---------------
    params, params_source = load_lgbm_params(args.params, args.params_key)
    log_target = bool(params.pop("log_target", True))   # not a LightGBM arg; notebook 05 flag
    to_t = np.log1p if log_target else (lambda y: np.asarray(y, float))
    from_t = np.expm1 if log_target else (lambda y: y)

    model = lgb.LGBMRegressor(n_estimators=MAX_TREES, random_state=SEED, n_jobs=-1,
                              verbose=-1, **params)
    model.fit(
        train[FEATURES], to_t(train[TARGET]),
        eval_set=[(val[FEATURES], to_t(val[TARGET]))],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )
    predict_price = lambda X: from_t(model.predict(X[FEATURES]))
    val_metrics = regression_metrics(val[TARGET], predict_price(val))
    test_metrics = regression_metrics(test[TARGET], predict_price(test))  # touched once

    print("\nTest-month metrics")
    print(f"  {'':18}{'R2':>8}{'MAPE %':>9}{'MdAPE %':>9}{'MAE $':>12}")
    for label, m in [("LinearRegression", lr_test), ("LightGBM (app)", test_metrics)]:
        print(f"  {label:18}{m['R2']:>8.3f}{m['MAPE_%']:>9.2f}{m['MdAPE_%']:>9.2f}{m['MAE_$']:>12,.0f}")

    # ---- save artifact -------------------------------------------------------
    q = train[FEATURES].quantile([0.01, 0.99])
    artifact = {
        "model": model,
        "features": FEATURES,
        "log_target": log_target,
        "price_bounds": [float(lo), float(hi)],            # frozen train-only thresholds
        "feature_ranges": {c: [float(q.loc[0.01, c]), float(q.loc[0.99, c])] for c in FEATURES},
        "metrics": {"validation": val_metrics, "test": test_metrics, "baseline_test": lr_test},
        "meta": {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "train_window": f"{train_months[0]} to {train_months[-1]}",
            "val_month": str(val_m), "test_month": str(test_m),
            "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
            "best_iteration": int(model.best_iteration_ or MAX_TREES),
            "seed": SEED, "data_file": args.data,
            "lgbm_params": {**params, "log_target": log_target}, "params_source": params_source,
            "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                         "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                         "numpy": np.__version__},
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out)
    print(f"\nSaved {out}")
    print(json.dumps(artifact["meta"], indent=2))


if __name__ == "__main__":
    main()
