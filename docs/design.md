# Design notes

What I'm building and why. The decision log at the end records changes.

## Problem

A card-not-present payment gets one of three answers before the authorization
times out: approve, send to manual review, or decline. The risk check is a small
part of that window, so I give the scoring service 30 ms at p99, measured from
the client (see Serving).

I pick models by total cost: fraud that gets through, good customers who get
declined, and analyst time spent on reviews. I assume a fixed review team that
can look at 1% of traffic. AUC is reported, but it doesn't decide anything.

## Data

IEEE-CIS Fraud Detection (Vesta, Kaggle 2019).

| file | rows | columns |
|---|---|---|
| train_transaction.csv | 590,540 | 394 |
| train_identity.csv | 144,233 | 41 |

About 3.5% of transactions are fraud. Identity data exists for roughly a quarter
of them, so identity is LEFT joined on `TransactionID`. `TransactionDT` is a
seconds offset from an unknown start and covers about six months. The Kaggle test
files cover the following six months, after a gap of about a month, and have no
public labels. I use them only for drift replay.

Vesta labels a transaction with a reported chargeback as fraud, along with later
transactions linked to the same card, account, email, or address. So fraud labels
cluster by customer.

## Evaluation setup

A random K-fold split would overstate performance here. Feature distributions
shift over the six months, and because labels cluster by customer, the model can
score well by recognising customers it saw labeled as fraud on the other side of
the split.

I split by day (`TransactionDT // 86400`), with boundaries in `config.toml`:

| split | days | used for |
|---|---|---|
| train | start to 119 | fitting |
| valid | 120 to 149 | early stopping, feature and hyperparameter choices |
| calib | 150 to 164 | calibrator, review minimum, comparing candidates on cost |
| test | 165 to end | reported numbers only |

Metrics:
- ranking: PR-AUC, ROC-AUC, recall at 1% false positive rate
- money: share of fraud dollars caught, expected cost per 1,000 transactions
- calibration: Brier score, expected calibration error

Expected cost per 1,000 transactions picks the model, but it needs calibrated
probabilities and calibration happens after valid. So valid choices use PR-AUC
and log loss. Candidates (baselines, weighted and unweighted LightGBM) are
compared on calib: calibrator and review minimum fitted on its first half, cost
measured on its second. A week of data can swing on a few large frauds, so small
differences count as ties. The winner's calibrator and minimum are refit on all
of calib.

Test metrics are also reported on transactions whose customer key (see Features)
never appears in train. The gap shows how much of the score comes from
recognising known customers.

Chargebacks arrive weeks after the transaction, so a model trained at day 120
wouldn't know the latest labels. I'll train once with all labels and once with
the final 30 days of train dropped from the training rows. Those rows still feed
later transactions' aggregates; their features were known even though their
labels weren't.

## Features

Raw columns: amount, product code, card fields, address, email domains, the
`C`, `D` and `M` groups, a reduced set of `V` columns, and identity fields.

Most `D` columns are day counts since some event, such as the card first being
seen. Subtracting them from the transaction day should give dates that stay
constant per customer. I'll convert only the columns EDA shows behave that way.

Customer key: `card1 + addr1 + (day - D1)`, the approximate customer identity
from the winning Kaggle solution. I use it only to group aggregates, never as a
model input by itself.

Point-in-time aggregates per `card1` and per customer key:
- transaction count and amount sum over the last 1 hour, 24 hours, and 7 days
- time since the previous transaction
- amount relative to that entity's running mean
- distinct devices and email domains over 7 days

Transactions are ordered by `TransactionDT`, then `TransactionID`, and each
aggregate sees only transactions earlier in that order, so offline and online
agree when two transactions share a timestamp. No aggregate uses labels (such
as a customer's prior fraud count): at scoring time the recent labels don't
exist yet.

The 339 `V` columns are heavily redundant and fall into groups that share a
missing-value pattern. I keep a few per group, chosen by correlation on train,
and check the effect on validation PR-AUC and inference time.

Offline, features are DuckDB SQL (`sql/`) with window functions over Parquet.
Online, the API keeps rolling per-entity state in Python (`online.py`). Two
implementations invite training/serving skew, so a test replays a window through
both and requires them to match within floating-point tolerance.

## Model

LightGBM, binary objective, early stopping on the valid split.

Three baselines come first: approve everything (the cost of doing nothing), a
rule on amount, and logistic regression on about 20 features. If LightGBM doesn't
beat logistic regression by an amount that matters in dollars, that's the
result.

Class imbalance: 3.5% positives is manageable for gradient boosting, so I don't
resample. SMOTE interpolates between rows, which makes little sense with this
many missing values and categorical fields. I compare unweighted training against
`scale_pos_weight` after calibration, on cost, since weighting distorts the raw
probabilities.

## Calibration

The policy multiplies probabilities by dollar amounts, so a predicted 0.2 has to
mean fraud about 20% of the time. I compare Platt scaling and isotonic regression
by log loss, using the same two halves of calib. Test gets a reliability
diagram and expected calibration error.

Neither method needs scikit-learn at serving time: Platt is two coefficients,
isotonic is stored breakpoints applied with `np.interp`. A test checks the
serving version against the training version.

## Decision policy

Cost of each action, by true outcome:

| action | fraud | legitimate |
|---|---|---|
| approve | amount + chargeback fee | 0 |
| review | review cost + (1 - reviewer catch rate) x (amount + fee) | review cost + customer friction |
| decline | 0 | share of amount lost (margin, churn) |

With calibrated probability p and the amount, each action has an expected cost,
and the policy picks the cheapest. The cut-offs follow from the costs and move
with the amount. With the current config values a $20 transaction is never worth
reviewing (the review alone costs more than declining it), while a $2,000 one
goes to review at a fraud probability well under 1%.

The live service can't rank a whole day and keep the top 1% for review; it
decides each request as it arrives. So a transaction goes to review only when
that saves at least some minimum over the next-best action, which it gets
otherwise. I set the minimum on calib so reviews come to 1% of volume, and
report the review rate it produces on test, since drift can push it over
capacity.

All cost numbers are my assumptions and live in `config.toml`. I report a
sensitivity table: total cost and action rates with each one halved and
doubled. For the catch rate I halve and double the miss rate instead, since 0.9
can't double.

## Serving

FastAPI with `POST /score` and `GET /healthz`. A request carries the raw
transaction fields. The service validates it, builds features from the online
state, runs the model, applies the calibrator and the policy, updates the state
with this transaction, and returns the score, the action, and the model version.

The handler is `async def` with no `await` inside, so requests run one at a time
on the event loop and can't interleave state reads and writes (a plain `def`
handler would run in a thread pool and race). At startup the service loads a
state snapshot built by running `online.py` over all transactions before the
replay window; without it every customer would look new.

The model runs as ONNX in ONNX Runtime, so the serving image needs no LightGBM,
scikit-learn, or pandas, and the thread count is explicit (one intra-op thread
for single-row requests). A test requires ONNX and native LightGBM predictions to
match within 1e-5. I'll benchmark native single-row prediction too and report
whichever is faster.

Latency is measured by the replay client in bench mode. It sends 200 requests
per second on a fixed schedule whether or not earlier ones have returned, and
times each from its scheduled send time. Waiting for each response before
sending the next would hide queueing delay and flatter p99. One worker, hardware
stated with the results. The service also times each stage above, so a slow
p99 can be traced to a stage or to queueing.

Known limitation: in-process state means one worker. Several instances would
need a shared store keyed by entity; the state sits behind one small class so
that change stays contained.

## Drift replay

In drift mode the replay client sends transactions in time order, one at a time
so the state updates in the same order as offline, and logs each request's
features, score, and action to Parquet. A monitoring job builds weekly Evidently
reports against the training window: per-feature drift, score distribution, and
action rates. Labels are joined after a delay to compute the cost incurred.

Two replays:
1. Days 120 to the end of the labeled data, about nine weeks (the test split
   alone is under three weeks, too short for weekly windows). Labels are known,
   so I can check whether drift alerts line up with real cost increases. Valid
   and calib were used for early stopping and calibration, so only the test
   weeks give an out-of-sample cost.
2. The Kaggle test files, unlabeled. This is the realistic case: drift signals
   are all you have until chargebacks arrive.

Plus one injected shift (for example, scaling amounts for one product code) to
check the detectors catch a known change.

Some features drift by construction, such as `D` columns converted to dates, and
that doesn't necessarily hurt the model. I want to measure which drift signals
predict a cost increase instead of assuming every alert matters.

## Not building

- Kafka or another broker. "Real-time" here means scoring each request as it
  arrives; the replay client is the stream.
- Redis or a feature store product (see the known limitation).
- Kubernetes, docker-compose, Grafana. One container, one process.
- Hyperparameter search frameworks. Early stopping plus a small manual grid is
  enough.
- Deep learning and graph models. Possibly useful, but a different project.

## Open questions

- Whether `onnxmltools` converts LightGBM categorical splits correctly. If the
  parity test fails, the fallback is integer-encoding categoricals.
- ONNX tree operators store thresholds as float32 and LightGBM uses float64, so
  a value right at a threshold can take a different branch and fail the 1e-5
  check. If that happens I'll report how many rows and by how much.
- The customer key is an approximation. Some customers will be split across keys
  and some merged. The unseen-key slice limits how much this can flatter results.

## Decision log

- 2026-12-07: Initial design. Time-based splits with a separate calibration
  window; cost-based three-action policy; LightGBM to ONNX behind FastAPI;
  in-process online state; replay client shared between latency benchmark and
  drift replay.
- 2026-12-07: Review capacity enforced online by a minimum-saving rule set on
  calib, instead of ranking a whole day after the fact. Feature ordering ties
  broken by `TransactionID`. Labeled drift replay widened from the test split to
  days 120 onward. Load generation runs on a fixed schedule so queueing delay
  shows up in p99.
- 2026-12-07: Candidates compared on cost within calib (fit on the first half,
  scored on the second), not on test. Sensitivity varies the reviewer miss
  rate. Serving state starts from a snapshot and is updated by one request at a
  time.
