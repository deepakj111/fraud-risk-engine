# fraud-risk-engine

Transaction fraud scoring on the IEEE-CIS dataset (590k card-not-present
transactions, about 3.5% fraud). The focus is on what decides whether a fraud
model works outside a notebook: evaluation split by time so it doesn't leak,
approve/review/decline decisions driven by a cost matrix instead of a fixed
threshold, calibrated probabilities, a scoring API with a p99 latency budget of
30 ms, and replaying later months through the service to see how drift shows up.

**Status:** in progress. The reasoning behind each choice is in
[docs/design.md](docs/design.md). Results will be added here as they are
measured.

Stack: DuckDB and Parquet for data and point-in-time features, LightGBM,
ONNX Runtime for serving, FastAPI, MLflow for experiment tracking, Evidently for
drift reports.

## Layout

```
config.toml        split boundaries, model settings, cost assumptions
sql/               DuckDB SQL for ingest and point-in-time features
src/fraudrisk/
  data.py          CSV to Parquet, split assignment
  features.py      runs the feature SQL, builds training frames
  online.py        per-entity rolling state used by the API
  train.py         baselines, LightGBM, calibration, MLflow logging
  evaluate.py      ranking, calibration and cost metrics
  policy.py        cost matrix and approve/review/decline decisions
  export.py        ONNX export and parity checks
  serve.py         FastAPI app
  replay.py        sends transactions to the API in time order
  monitor.py       Evidently drift reports over replay logs
tests/
docs/design.md
```

## Running

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), and a Kaggle account that
has accepted the
[competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules).
The stages are being built in order, so later targets don't work yet.

```bash
make setup     # install dependencies
make data      # download and convert to Parquet
make train     # features, baselines, LightGBM, calibration
make export    # ONNX export and parity checks
make serve     # start the API on :8000
make bench     # latency benchmark against the running API
make replay    # replay later months through the API, write drift reports
make check     # lint, type check, tests
```
