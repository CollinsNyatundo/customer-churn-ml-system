"""
scripts/evaluate_bcg_holdout.py
-------------------------------
Clean holdout evaluation on the real BCG PowerCo data only.

Uses the project's own cleaning, price aggregation and feature functions, but:
  - keeps only features derived from client_data.csv and price_data.csv
    (no synthetic CRM, support or billing columns),
  - selects the model and the decision threshold on the validation split,
  - scores the held-out test split exactly once.

It also checks PowerCo's price-sensitivity hypothesis with permutation importance.

Run:
    python scripts/evaluate_bcg_holdout.py            # writes reports/holdout_results.json
    python scripts/evaluate_bcg_holdout.py --out PATH
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.preprocessing import aggregate_price_data, clean_client_data  # noqa: E402
from src.data.sources.bcg_source import BCGClientSource, BCGPriceSource  # noqa: E402
from src.features.engineering import (  # noqa: E402
    FeatureThresholds,
    add_consumption_features,
    add_margin_features,
    add_price_sensitivity,
    add_tenure_features,
)

SEED = 42
REF_DATE = pd.Timestamp("2016-01-01")  # snapshot date of the BCG data
DROP_COLS = {"id", "churn", "date_activ", "date_end", "date_modif_prod", "date_renewal"}
PRICE_PREFIXES = ("price_", "dec_jan_diff_", "forecast_price")
PRICE_EXTRA = {"discount_flag", "forecast_discount_energy"}


def load_bcg_base(raw_dir: Path) -> tuple[pd.DataFrame, int]:
    """Clean and merge the two BCG files and add the features that need no fitted thresholds.

    Returns the frame and the number of customers dropped for a missing churn label.
    """
    try:
        client, _ = BCGClientSource(path=raw_dir / "client_data.csv").load()
        price, _ = BCGPriceSource(path=raw_dir / "price_data.csv").load()
    except FileNotFoundError as exc:
        raise SystemExit(
            f"Missing BCG input: {exc.filename}. Place client_data.csv and price_data.csv in {raw_dir}."
        ) from exc

    # clean_client_data casts churn to bool, which would turn a missing label into True
    missing = client["churn"].isna()
    client = client.loc[~missing].copy()

    df = clean_client_data(client).merge(aggregate_price_data(price), on="id", how="left")

    # December vs January 2015 price change per customer
    ordered = price.sort_values("price_date")
    cols = ["price_off_peak_var", "price_off_peak_fix"]
    diff = (ordered.groupby("id")[cols].last() - ordered.groupby("id")[cols].first()).add_prefix("dec_jan_diff_")
    df = df.merge(diff.reset_index(), on="id", how="left")

    df = add_tenure_features(df, reference_date=REF_DATE)
    df = add_price_sensitivity(df)
    return df.reset_index(drop=True), int(missing.sum())


def add_threshold_features(df: pd.DataFrame, train_idx: np.ndarray) -> pd.DataFrame:
    """Add consumption and margin features with quantile thresholds fitted on the training rows only."""
    thresholds = FeatureThresholds.from_dataframe(df.iloc[train_idx])
    df = add_consumption_features(df, thresholds=thresholds)
    return add_margin_features(df, thresholds=thresholds)


def split_indices(y: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """80/10/10 stratified train/validation/test row indices."""
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y.iloc[tmp], random_state=SEED)
    return tr, va, te


def build_models() -> dict[str, Any]:
    models: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1, random_state=SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=SEED
        ),
    }
    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            verbose=-1,
        )
    except ImportError:
        pass
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=SEED,
        )
    except ImportError:
        pass
    return models


def main(out_path: Path) -> None:
    df, n_missing_labels = load_bcg_base(ROOT / "data" / "raw")
    y = df["churn"].astype(int)
    tr_idx, va_idx, te_idx = split_indices(y)
    df = add_threshold_features(df, tr_idx)
    feat = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    cat_cols = [c for c in feat.columns if not (pd.api.types.is_numeric_dtype(feat[c]) or feat[c].dtype == bool)]
    num_cols = [c for c in feat.columns if c not in cat_cols]
    X = feat[num_cols + cat_cols].copy()
    X[num_cols] = X[num_cols].astype(float)
    X[cat_cols] = X[cat_cols].astype(str)
    price_cols = [c for c in num_cols if c.startswith(PRICE_PREFIXES) or c in PRICE_EXTRA]

    X_tr, X_va, X_te = X.iloc[tr_idx], X.iloc[va_idx], X.iloc[te_idx]
    y_tr, y_va, y_te = y.iloc[tr_idx], y.iloc[va_idx], y.iloc[te_idx]

    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    # 1. Fit on train, compare on validation only
    validation: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}
    for name, clf in build_models().items():
        pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X_tr, y_tr)
        p = pipe.predict_proba(X_va)[:, 1]
        validation[name] = {
            "pr_auc": round(float(average_precision_score(y_va, p)), 4),
            "roc_auc": round(float(roc_auc_score(y_va, p)), 4),
        }
        fitted[name] = pipe
        print(f"{name:20s} val PR-AUC {validation[name]['pr_auc']:.4f}  val ROC-AUC {validation[name]['roc_auc']:.4f}")

    # 2. Pick model and threshold on validation
    best = max(validation, key=lambda n: validation[n]["pr_auc"])
    pipe = fitted[best]
    p_va = pipe.predict_proba(X_va)[:, 1]
    prec, rec, thr = precision_recall_curve(y_va, p_va)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    threshold = float(thr[int(np.argmax(f1s))])

    # 3. One holdout evaluation
    p_te = pipe.predict_proba(X_te)[:, 1]
    yhat = (p_te >= threshold).astype(int)
    top10 = np.argsort(-p_te)[: int(len(p_te) * 0.10)]
    base_rate = float(y_te.mean())
    test = {
        "model": best,
        "threshold_from_validation": round(threshold, 4),
        "rows": int(len(y_te)),
        "churn_rate": round(base_rate, 4),
        "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
        "pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
        "precision": round(float(precision_score(y_te, yhat)), 4),
        "recall": round(float(recall_score(y_te, yhat)), 4),
        "f1": round(float(f1_score(y_te, yhat)), 4),
        "precision_top10pct": round(float(y_te.values[top10].mean()), 4),
        "lift_top10pct": round(float(y_te.values[top10].mean() / base_rate), 2),
        "share_of_churners_in_top10pct": round(float(y_te.values[top10].sum() / y_te.sum()), 4),
    }
    print(json.dumps(test, indent=2))

    # 4. Price-sensitivity check on validation (test stays untouched)
    pi = permutation_importance(
        pipe, X_va, y_va, scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=-1
    )
    importance = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    ranks = {c: int(importance.index.get_loc(c)) + 1 for c in price_cols}
    best_price = min(ranks, key=ranks.get)

    rng = np.random.default_rng(SEED)
    base_ap = float(average_precision_score(y_va, p_va))
    drops = []
    for _ in range(10):
        shuffled = X_va.copy()
        shuffled[price_cols] = shuffled[price_cols].values[rng.permutation(len(shuffled))]
        drops.append(base_ap - average_precision_score(y_va, pipe.predict_proba(shuffled)[:, 1]))

    change = df["dec_jan_diff_price_off_peak_var"]
    bucket = np.select([change > 0, change < 0], ["price_rose", "price_fell"], default="no_change")
    by_change = df.groupby(bucket)["churn"].agg(["mean", "size"])

    price_sensitivity = {
        "best_ranked_price_feature": best_price,
        "its_rank": ranks[best_price],
        "of_features": int(len(importance)),
        "n_price_features": len(price_cols),
        "val_pr_auc": round(base_ap, 4),
        "val_pr_auc_drop_when_all_price_features_shuffled": round(float(np.mean(drops)), 4),
        "churn_rate_by_dec_vs_jan_off_peak_energy_price": {
            k: {"churn_rate": round(float(v["mean"]), 4), "customers": int(v["size"])} for k, v in by_change.iterrows()
        },
    }
    print(json.dumps(price_sensitivity, indent=2))

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    result = {
        "run": {
            "commit": commit.stdout.strip() or "unknown",
            "data": "BCG PowerCo client_data.csv + price_data.csv (Forage job simulation)",
            "customers": int(len(df)),
            "dropped_missing_churn_label": n_missing_labels,
            "feature_thresholds": "fitted on the training split only",
            "features": int(len(X.columns)),
            "split": "80/10/10 stratified train/validation/test",
            "seed": SEED,
            "reference_date": str(REF_DATE.date()),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "validation": validation,
        "test": test,
        "top_features_by_permutation_importance": importance.head(15).round(5).to_dict(),
        "price_sensitivity": price_sensitivity,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Holdout evaluation on the BCG PowerCo data")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "holdout_results.json")
    main(parser.parse_args().out)
