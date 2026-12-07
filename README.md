# fraud-risk-engine

A scoring service that decides approve, review, or decline for each
card-not-present order at a US online merchant's checkout, by expected dollar
cost to the merchant, who carries the chargeback. Built on IEEE-CIS: 590k
e-commerce transactions, about 3.5% of them fraud. Leaderboard AUCs on this
well-worn dataset come from a different split and aren't the goal.

The model is a LightGBM classifier, but most of the work is around it:
- evaluation split by time, because random splits leak customers across folds,
  with intervals from a bootstrap over customers
- the cheapest action per order, with a limit on how many go to review, checked
  against Visa's 1.5% monthly fraud-and-dispute limit, which per-order costs
  don't price
- calibrated probabilities, since the cost math depends on them
- a scoring API with a 30 ms p99 budget, whose online features are tested
  against the offline SQL
- replaying later months through the API to see which drift signals predict
  higher cost

Status: design stage. The reasoning behind each choice is in
[docs/design.md](docs/design.md); results go here once measured.

Stack: DuckDB and Parquet for data and point-in-time features, LightGBM,
ONNX Runtime for serving, FastAPI, MLflow for experiment tracking, Evidently for
drift reports.

## Layout

Planned; files appear as each stage is built.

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
Stages are built in order; only `make setup` works so far.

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
