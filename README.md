# Customer Churn ML System

[![CI](https://github.com/CollinsNyatundo/customer-churn-ml-system/actions/workflows/ci.yml/badge.svg)](https://github.com/CollinsNyatundo/customer-churn-ml-system/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end reference project for customer-churn modeling: multi-source ingestion, reproducible feature engineering, model comparison, experiment tracking, a prediction API, monitoring utilities, and a dashboard.

The repository is production-shaped, not a turnkey production service. Synthetic CRM, support, and billing generators are enabled by default; live connectors, durable infrastructure, credentials, and operational ownership are deployment work.

## Highlights

- Scikit-learn pipelines for logistic regression, random forest, gradient boosting, XGBoost, LightGBM, CatBoost, and MLP
- Train/validation/test separation: model and threshold selection use validation data; the chosen model is evaluated once on the holdout test split
- Optional Optuna optimization and out-of-fold stacking
- Frozen feature thresholds and schema hashing to reduce training/serving skew
- MLflow tracking, Prefect flows, Feast definitions, FastAPI prediction endpoints, SHAP explanations, and drift/performance utilities
- CI on Python 3.11 and 3.12, plus Docker and benchmark jobs

## Scope and limitations

| Area | Current state |
|---|---|
| Data | BCG inputs plus synthetic generators by default; external APIs are opt-in |
| Feature store | Feast definitions with SQLite for local development |
| Tracking | MLflow, with an offline mode for tests/local workflows |
| Serving | FastAPI API-key boundary and Dash demonstration dashboard |
| Deployment | Example Docker Compose and Kubernetes manifests |
| Persistence | Requires deployment-specific databases, registries, and secret management |

`reports/baseline_metrics.json` comes from `make run-e2e`, which also trains on the synthetic CRM, support and billing columns, so treat it as a pipeline smoke test. Quote the BCG-only holdout results below instead.

## Results on the BCG PowerCo data

PowerCo, a gas and electricity supplier to small and medium businesses, asked whether customers leave because of price. `scripts/evaluate_bcg_holdout.py` answers that with the real BCG client and price files only (no synthetic columns):

1. Split 14,606 customers 80/10/10 into train, validation and test, stratified on churn (9.7% churn). Rows with a missing churn label are dropped (none in the Forage export), and the consumption and margin quantile thresholds are fitted on the training split only.
2. Fit five models (logistic regression, random forest, gradient boosting, LightGBM, XGBoost) on train.
3. Pick the model on validation PR-AUC and the decision threshold on validation F1.
4. Score the test split once.

| Held-out test (1,461 customers) | Result |
|---|---|
| Selected model | LightGBM (validation PR-AUC 0.332) |
| ROC-AUC | 0.701 |
| PR-AUC | 0.376 (random baseline 0.097) |
| Precision / recall / F1 at the validation threshold (0.245) | 0.573 / 0.303 / 0.396 |
| Riskiest 10% of customers by score | 39% of all churners, 3.9× the base rate |

**Price sensitivity.** Price matters, but it is not the main driver. By permutation importance on validation, net and gross electricity margin, months to contract renewal and peak power demand rank highest; the best-ranked price feature (`price_off_peak_var_mean`) is 11th of 64. Shuffling all 31 price features together lowers validation PR-AUC from 0.332 to 0.244, so they carry signal as a group. Customers whose off-peak energy price rose between January and December 2015 churned at 11.6%, against 9.7% for those whose price fell.

**What did not help.** Comparing on 5-fold cross-validation repeated 3 times on the train and validation rows (test untouched), none of these beat the LightGBM above by more than the fold-to-fold spread (±0.02–0.04 PR-AUC):

| Change | CV PR-AUC | CV ROC-AUC |
|---|---|---|
| LightGBM, current features | 0.322–0.329 | 0.712 |
| + 25 extra price and date features (period differences, max monthly gaps, price-change counts) | 0.325 | 0.714 |
| LightGBM tuned with Optuna (40 trials) | 0.337 | 0.712 |
| CatBoost with native categorical handling | 0.315 | 0.706 |
| Rank-average of tuned LightGBM and CatBoost | 0.335 | 0.714 |
| Class-weighted random forest | 0.288 | 0.702 |
| Balanced random forest (undersampling per tree) | 0.266 | 0.700 |

That matches other public work on this dataset, which reports random-split ROC-AUC of about 0.62–0.72. The 2015 snapshot has no service history, competitor prices or complaint data, so the remaining signal is limited. Published results far above that usually come from resampling or feature fitting before the split.

These numbers come from one split with seed 42. Expect some movement with a different seed. The full output, including commit, reference date and package versions, is in [`reports/holdout_results.json`](reports/holdout_results.json).

Reproduce:

```bash
# put client_data.csv and price_data.csv from the BCG Forage job simulation in data/raw/
make evaluate-holdout
```

## Architecture

```text
Source adapters -> validation/merge -> feature engineering -> Feast sink
                                              |
                                              v
                              model sweep -> validation selection
                                              |
                                              v
                                  one holdout evaluation -> MLflow
                                              |
                           FastAPI + dashboard + monitoring utilities
```

## Local setup

```bash
git clone https://github.com/CollinsNyatundo/customer-churn-ml-system.git
cd customer-churn-ml-system
python3.12 -m venv .venv   # 3.11 or 3.12; the pinned pandas 2.2.2 does not build on 3.13
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Run the isolated tests:

```bash
pytest tests/ --ignore=tests/benchmarks
```

Run the local pipeline and services:

```bash
make run-e2e
docker compose up --build
```

Review `.env.example` before enabling external data sources. Never commit source datasets, service credentials, or generated model artifacts.

## Repository map

```text
src/data/          ingestion, validation, and feature-store sink
src/features/      deterministic feature engineering and thresholds
src/models/        algorithms, optimization, stacking, selection
src/monitoring/    drift, performance, and alert utilities
src/pipeline/      Prefect tasks and flows
api/               prediction and explanation API
feature_store/     Feast entities, views, and services
tests/             unit, integration, and benchmark tests
```

## License

[MIT](LICENSE)
