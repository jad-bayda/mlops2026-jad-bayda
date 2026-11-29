# mlops2026-jad-bayda — Pricing rental listings

A complete ML system that suggests a nightly price (in credits) for a new rental listing:
raw data → cleaning → features → training (MLflow + registry) → promotion gate →
batch scoring and an online API, both logging every prediction.

Registered model: **`rental-pricing`** · aliases **`champion`** / **`challenger`** ·
released champion: **`model-v3`**.

## Project structure

```
src/rental_pricing/
├── base.py            # Stage: the shared interface of every stage (run())
├── config.py          # model name, experiment name, target, random seed
├── preprocess.py      # clean_rows / RowCleaner (keeps every row) + PreprocessStage (training)
├── features.py        # FeatureBuilder (scikit-learn transformer) + FeaturesStage
├── models.py          # ModelFamily interface: hgb (gradient boosting), rf (random forest)
├── train.py           # TrainStage: fit, log to MLflow, register, set alias
├── split.py           # SplitStage: drop-2 training part / holdout of NEW listings
├── promote.py         # PromoteStage: champion vs challenger on the holdout
├── prediction_log.py  # PredictionLogger: FileLogger / DatabaseLogger
├── scoring.py         # Predictor (model loader) + BatchScoreStage
└── service.py         # FastAPI app: POST /predict, GET /health
scripts/               # one CLI per job: only parses arguments and calls a stage
tests/                 # pytest + tests/data/sample.csv (tiny dirty sample used by CI)
mlflow/Dockerfile      # MLflow server image + Postgres driver (from the lab)
Dockerfile · compose.yaml · .env.example · .github/workflows/{ci,cd}.yml · listing.json
```

Data (git-ignored): `data/drop-1/listings.csv`, `data/drop-2/listings.csv`, `data/landmarks.csv`.

## Design choices

- **The model is one scikit-learn `Pipeline`: `RowCleaner → FeatureBuilder → estimator`.**
  Batch scoring and the API give the model *raw* listings, so they apply exactly the same
  cleaning and features as training (no train/serve skew).
- **Two kinds of cleaning.** `RowCleaner` fixes values but never removes a row: one spelling
  per category, `t/f → 1/0`, dates parsed, impossible values (`bedrooms = -1`, `guests = 0`,
  `min_nights = 9999`) → missing. It is idempotent. Only the *training* preprocessing removes
  rows: exact duplicates, a listing twice in a file, rows without a valid price. So scoring
  returns one prediction per input row, duplicates and dirty rows included.
- **Features (≈93):** numeric columns, one-hot room / property (rare types → `other`) / area,
  ordered response time, bathrooms parsed from `bath_desc`, one column per amenity, dates as
  days, distance to every landmark, ratios. `fit()` learns the categories on the training
  data only; `transform()` works on any input, even one listing.
- **Two model families behind one interface:** `hgb` (HistGradientBoosting) and `rf`
  (RandomForest). Same pipeline, chosen with `--family`.

## Metric: what we optimise, and why

We are graded on **MAE in credits**, so MAE is what we report and what the promotion gate uses.

Prices are very skewed (median ≈ 90, a few listings above 2,000). The model is trained on
**`log1p(price)` with absolute-error (L1) loss**:

- L1 loss estimates the **median**, which is exactly what minimises MAE;
- the median does not change under a monotonic transform such as `log`, so we still target
  the median price;
- on the log scale the rare expensive listings do not dominate the trees' splits.

| Model, trained on drop 1 (MAE on new drop-2 listings) | MAE |
|---|---|
| Baseline: always the training median | 43.9 |
| Random forest, log target | 30.9 |
| Gradient boosting, raw price, L1 | 30.0 |
| **Gradient boosting, log1p target, L1** | **28.7** |

Validation inside each run: 20 % of the listings held out by `listing_key` (`val_mae`) and a
median baseline (`baseline_val_mae`).

## Champion / challenger

1. Champion: `hgb` trained on drop 1 → `rental-pricing` v2 `@champion`.
2. `split.py`: holdout = half of the listings that are **new in drop 2** (found with
   `listing_key`) — that is what the hidden set looks like.
3. Challenger: `hgb` trained on drop 1 + the rest of drop 2 (never the holdout) → v3 `@challenger`.
4. `promote.py`: both scored on the holdout; `@champion` moves only if the challenger's MAE is
   lower. Result: **v2 31.91 vs v3 30.14 → promoted**.

## Run with `uv run` (laptop)

```powershell
uv sync
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"   # predictions are logged to logs/<run-id>/predictions.csv

# drop 1 -> champion
uv run python scripts/preprocess.py --input data/drop-1/listings.csv --output data/clean/drop1.csv
uv run python scripts/features.py --input data/clean/drop1.csv --output data/clean/features_drop1.csv
uv run python scripts/train.py --train data/clean/drop1.csv --family rf --data-tag drop-1
uv run python scripts/train.py --train data/clean/drop1.csv --family hgb --data-tag drop-1 --alias champion

# drop 2 -> challenger -> promotion gate
uv run python scripts/preprocess.py --input data/drop-2/listings.csv --output data/clean/drop2.csv
uv run python scripts/split.py --reference data/drop-1/listings.csv --current data/clean/drop2.csv --train-output data/clean/drop2_train.csv --holdout-output data/clean/holdout.csv
uv run python scripts/train.py --train data/clean/drop1.csv data/clean/drop2_train.csv --family hgb --data-tag drop-2 --alias challenger --eval data/clean/holdout.csv
uv run python scripts/promote.py --holdout data/clean/holdout.csv

# scoring
uv run python scripts/batch_score.py --input data/drop-2/listings.csv --output data/predictions.csv
uv run python scripts/serve.py     # http://localhost:8000/docs

# checks
uv run ruff check .
uv run pytest -q
```

## Run with `docker compose`

Stack: `db` (Postgres: MLflow store + `monitoring` database), `adminer`
(http://localhost:8081), `mlflow` (http://localhost:5001), and our services `jobs`, `batch`
and `api` (image `ghcr.io/jad-bayda/mlops2026-jad-bayda`, built by CD). Our services use
`MLFLOW_TRACKING_URI=http://mlflow:5000` and log predictions to table `predictions` in
database `monitoring`. `./data`, `./release` and `./logs` are bind-mounted at `/app/...`.

```powershell
Copy-Item .env.example .env
docker compose pull          # or: docker compose build
docker compose up -d db adminer mlflow

docker compose run --rm jobs scripts/preprocess.py --input data/drop-1/listings.csv --output data/clean/drop1.csv
docker compose run --rm jobs scripts/train.py --train data/clean/drop1.csv --family rf --data-tag drop-1
docker compose run --rm jobs scripts/train.py --train data/clean/drop1.csv --family hgb --data-tag drop-1 --alias champion
docker compose run --rm jobs scripts/preprocess.py --input data/drop-2/listings.csv --output data/clean/drop2.csv
docker compose run --rm jobs scripts/split.py --reference data/drop-1/listings.csv --current data/clean/drop2.csv --train-output data/clean/drop2_train.csv --holdout-output data/clean/holdout.csv
docker compose run --rm jobs scripts/train.py --train data/clean/drop1.csv data/clean/drop2_train.csv --family hgb --data-tag drop-2 --alias challenger --eval data/clean/holdout.csv
docker compose run --rm jobs scripts/promote.py --holdout data/clean/holdout.csv
```

### Batch scoring

```powershell
# default model: models:/rental-pricing@champion
docker compose run --rm batch --input data/<file>.csv --output data/predictions.csv
# released model folder
docker compose run --rm batch --input data/<file>.csv --output data/predictions.csv --model-uri release/model
```

Output: `row_id,prediction`, one row per input row. Each prediction is logged with
`logged_at, inputs, prediction, model_name, model_version, model_alias, latency_ms`
(for batch: job time / rows). With `release/model`, version and alias are `NULL`.
Check the log in Adminer: System PostgreSQL, server `db`, user/password from `.env`,
database `monitoring`, table `predictions`.

### Online service

```powershell
docker compose up -d api
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '@listing.json'
```

## Releasing the champion

```powershell
Remove-Item release -Recurse -Force -ErrorAction SilentlyContinue
$env:MLFLOW_TRACKING_URI = "http://localhost:5001"
uv run mlflow artifacts download --artifact-uri "models:/rental-pricing@champion" --dst-path release/model
Compress-Archive release/model release/model.zip
```

Then GitHub → Releases → tag `model-v<champion version>` (here `model-v3`) → attach
`release/model.zip` → Publish.

## Git and CI/CD

- Branches `<type>/<description>`, no commits on `master`, every change through a pull
  request, branches kept after merge, Conventional Commits.
- **CI** (`.github/workflows/ci.yml`, every PR): `uv sync --locked`, `ruff check`,
  preprocessing of `tests/data/sample.csv`, `pytest`.
- **CD** (`.github/workflows/cd.yml`, every merge to `master`): build the image and push it to
  `ghcr.io/jad-bayda/mlops2026-jad-bayda` (`latest` + commit SHA).