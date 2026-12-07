# Design notes

What I'm building and why. The decision log at the end records changes.

## Problem

An online merchant scores each card-not-present order at checkout: approve,
hold for manual review, or decline. I take the view of whoever carries the
chargeback, the merchant or a provider that guarantees its payments. The score
sits on the checkout path, so I assume a budget of 30 ms at p99, measured from
the client.

I pick models by total cost: fraud that gets through, good customers who get
declined, and analyst time spent on reviews. I assume a review team that can
look at 1% of orders. Success means beating the cheapest baseline on cost per
1,000 orders by more than the uncertainty, within review capacity. AUC is
reported, but it doesn't decide anything.

## Data

IEEE-CIS Fraud Detection (Vesta, Kaggle 2019). It's heavily used, but few public
datasets have transaction order, fields to reconstruct customers, and a later
unlabeled period. Leaderboard AUCs use a different split and aren't comparable.

| file | rows | columns |
|---|---|---|
| train_transaction.csv | 590,540 | 394 |
| train_identity.csv | 144,233 | 41 |

About 3.5% of transactions are fraud. Identity data exists for about a quarter
of them (LEFT join on `TransactionID`). `TransactionDT` is a seconds offset from
an unknown start, covering about six months. The Kaggle test files cover the
next six months, after a gap of about a month, with no public labels; I use them
only for drift replay.

Vesta labels a transaction with a reported chargeback as fraud, along with later
transactions linked to the same card, account, email, or address. So fraud labels
cluster by customer.

## Evaluation setup

A random K-fold split would overstate performance: features shift over time,
and the model could recognise customers labeled as fraud on the other side of
the split.

I split by day (`TransactionDT // 86400`), with boundaries in `config.toml`:

| split | days | used for |
|---|---|---|
| train | start to 119 | fitting |
| valid | 120 to 149 | early stopping, feature and hyperparameter choices |
| calib | 150 to 164 | calibrator, review minimum, comparing candidates on cost |
| test | 165 to end | reported numbers only |

The model isn't refit on train plus valid, so the calibrator sees scores from
the model that ships, and at the start of test its newest label is about 45
days old.

Metrics:
- ranking: PR-AUC, ROC-AUC, recall at 1% false positive rate
- money: expected cost per 1,000 transactions, share of fraud dollars caught,
  false-decline rate
- calibration: log loss, Brier score, expected calibration error

Calib and test are two to three weeks each, and a few large frauds can swing
cost. Every reported number gets a 90% interval from a paired bootstrap over
customer keys, not rows, since labels cluster by customer.

Cost needs calibrated probabilities, so valid choices use PR-AUC and log loss.
Candidates (baselines, weighted and unweighted LightGBM) are compared on calib:
calibrator and review minimum fitted on its first half, cost measured on its
second. A cost difference whose interval covers zero is a tie, and the simpler
candidate wins. The winner is refit on all of calib and recorded in the
decision log before test is read, once.

Test metrics are also reported on transactions whose customer key (see Features)
never appears in train, which shows how much of the score is recognising known
customers. False-decline rates are split by product code and by whether identity
data is present.

Headline numbers assume every label before test is known, which chargeback
delay makes optimistic. The label-delay run drops the final 30 days of train
from the training rows; they still feed later aggregates, since their features
were known. Calibrating on immature labels isn't simulated.

## Features

Raw columns: amount, product code, card fields, address, email domains, the
`C`, `D` and `M` groups, a reduced set of `V` columns, and identity fields.

Most `D` columns count days since some event, so `day - D` should be constant
per customer. I convert only the columns EDA shows behave that way.

Customer key: `card1 + addr1 + (day - D1)`, the approximate customer identity
from the winning Kaggle solution, standing in for the account ID a real
merchant would have. I use it only to group aggregates, never as a model input.

Point-in-time aggregates per `card1` and per customer key:
- transaction count and amount sum over the last 1 hour, 24 hours, and 7 days
- time since the previous transaction
- amount relative to that entity's running mean
- distinct devices and email domains over 7 days

Transactions are ordered by (`TransactionDT`, `TransactionID`) and each
aggregate sees only earlier ones, so offline and online agree on timestamp ties.

No feature uses labels, such as a customer's prior fraud count. Recent labels
don't exist at scoring time, and older ones would mostly reproduce Vesta's rule
that later transactions of a fraud customer are fraud.

The 339 `V` columns are redundant and grouped by shared missing-value patterns.
I keep a few per group, chosen by correlation on train.

Offline, features are DuckDB SQL over Parquet (`sql/`); online, the API keeps
per-entity state in Python (`online.py`). A test replays a window through both
and requires them to match within floating-point tolerance.

## Model

LightGBM, binary objective, early stopping on valid, fixed seed in deterministic
mode. Each MLflow run logs the config and hashes of the lockfile and raw files.

Three baselines come first: approve everything (the cost of doing nothing), a
rule on amount, and logistic regression on about 20 features. If LightGBM doesn't
beat logistic regression by an amount that matters in dollars, that's the
result.

3.5% positives is manageable for gradient boosting, and SMOTE makes little sense
with this many missing and categorical fields, so I don't resample. Unweighted
and `scale_pos_weight` training are compared after calibration, on cost.

## Calibration

The policy multiplies probabilities by dollar amounts, so a predicted 0.2 has to
mean fraud about 20% of the time. I compare Platt scaling and isotonic regression
by log loss, using the same two halves of calib.

Most scores sit near zero, so equal-width bins would put almost every row in the
first one. Test calibration error uses equal-count bins and is also checked
within amount bands, since large orders drive cost. At serving time Platt is two
coefficients and isotonic is breakpoints applied with `np.interp`, tested
against the training version.

## Decision policy

Cost of each action, by true outcome:

| action | fraud | legitimate |
|---|---|---|
| approve | amount + chargeback fee | 0 |
| review | review cost + (1 - reviewer catch rate) x (amount + fee) | review cost + customer friction |
| decline | 0 | share of amount lost (margin, churn) |

The policy picks the action with the lowest expected cost given calibrated p and
the amount, so cut-offs follow from the costs and move with the amount. With
the current config values a $20 transaction is never worth reviewing (the
review alone costs more than declining it), while a $2,000 one goes to review
at a fraud probability well under 1%.

The live service can't rank a whole day and keep the top 1% for review. So a
transaction goes to review only when that saves at least some minimum over the
next-best action, which it gets otherwise. I set the minimum on calib so reviews
come to 1% of volume, and report the daily review rate on test.

The table prices each order on its own, so a small approved fraud that is a
card test ahead of a larger one costs more than it says.

All cost numbers are my assumptions, in `config.toml`. A sensitivity table
shows total cost and action rates with each halved and doubled (the catch rate
through its miss rate, since 0.9 can't double).

## Serving

FastAPI with `POST /score` and `GET /healthz`. The service validates the raw
transaction fields, builds features from the online state, runs the model,
calibrator and policy, updates the state, and returns the score, the action, and
the bundle version. Model, calibrator, review minimum, and feature list ship as
one versioned bundle, since a new model with an old calibrator breaks the
policy. A repeated `TransactionID` gets the stored response without touching
state, so retries can't inflate velocity counts.

The handler is `async def` with no `await`, so requests run one at a time on the
event loop and can't interleave state reads and writes (a plain `def` handler
would run in a thread pool and race). At startup the service loads the bundle
and a state snapshot built by running `online.py` over all transactions before
the replay window, then runs a warm-up prediction before `/healthz` reports
ready. Without a snapshot it refuses to start: empty state makes every customer
look new and silently shifts scores. On an error or timeout the caller falls
back to the amount rule, which needs no state and has a measured cost.

The model runs in ONNX Runtime with one intra-op thread, so the serving image
needs no LightGBM, scikit-learn, or pandas. A test requires ONNX and native
LightGBM predictions to match within 1e-5. I'll benchmark native single-row
prediction too and report whichever is faster.

In bench mode the replay client sends on a fixed schedule whether or not earlier
requests have returned, timing each from its scheduled send, so queueing shows
up in p99. I step the rate from 100 to 800 requests per second to find the
highest rate one worker holds under 30 ms, which with in-process state is the
system's capacity. The client logs its own send lag and
runs on separate cores. The service times each stage, so a slow p99 traces to a
stage or to queueing.

Known limitation: in-process state means one worker, and a restart loses updates
since the snapshot, so velocity features undercount until their windows refill.
A shared store keyed by entity would fix both; the state sits behind one small
class to contain that change. A real deployment would also receive card tokens,
not card data.

## Drift replay

In drift mode the replay client sends transactions one at a time in
(`TransactionDT`, `TransactionID`) order and logs requests and responses to
Parquet. The monitoring job rebuilds features from the logged requests with the
offline SQL (parity makes them match the service) and builds weekly Evidently
reports against the training window: feature drift, score distribution, action
rates.

Two replays:
1. Days 120 to the end of the labeled data, about nine weeks. Only the test weeks
   give an out-of-sample cost.
2. The Kaggle test files, unlabeled: the realistic case, where drift signals are
   all you have until chargebacks arrive.

Plus one injected shift (amounts scaled for one product code) to check the
detectors catch a known change.

Realized cost is computed twice: with every label, and with only what a live
system would see (chargebacks on approvals after the delay, analyst outcomes on
reviews, nothing on declines). The gap shows what monitoring on observed labels
misses, and the observed set is what a retrained model would learn from.

Some features, such as `D` columns converted to dates, drift by construction
without hurting the model. I want to measure which drift signals predict a cost
increase; nine weeks can show that for this data, not establish a rule.

Review and decline rates need same-day action: a jump overflows the queue or
turns good customers away, and the review minimum is the first lever. Feature
drift is for diagnosis. Retraining would run on a schedule as labels mature, not
on a drift alert.

## Not building

- Kafka or another broker. "Real-time" here means scoring each request as it
  arrives; the replay client is the stream.
- Redis or a feature store product (see the known limitation).
- Kubernetes, docker-compose, Grafana. One container, one process.
- Shadow and canary rollout. Replaying traffic through two bundles is the
  offline version of shadow mode.
- Reason codes in the API. Analysts need them; I'd compute SHAP values for
  reviewed orders outside the scoring path.
- An exploration holdout. A live system must review a small random share of
  would-be declines to learn whether they were right; every row here already
  has a label.
- Hyperparameter search frameworks. Early stopping and a small manual grid.
- Graph models. Much of their gain here would likely come from the entity links
  Vesta's labels propagate along, which the per-entity aggregates already use.
- LLMs. The inputs are anonymized tabular fields with no text.

## Open questions

- Whether `onnxmltools` converts LightGBM categorical splits correctly. If the
  parity test fails, the fallback is integer-encoding categoricals.
- ONNX stores tree thresholds as float32, LightGBM as float64. If values at a
  threshold break the 1e-5 check, I'll report how many rows and by how much.
- The customer key splits some customers and merges others. The unseen-key
  slice limits how much this can flatter results.
- Vesta computed the `C`, `D` and `V` columns, and I can't check whether they used
  only earlier data. My leakage test covers my own aggregates.
- The drift study has under three out-of-sample weeks. A second model trained
  before day 60 would give four months with the same code.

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
- 2026-12-07: Merchant checkout framing, where manual review exists. Bootstrap
  intervals over customer keys decide ties. Equal-count ECE bins. Stepped
  benchmark rates. One versioned bundle; idempotent transaction IDs; no start
  without a snapshot; amount-rule fallback. Cost from observable labels too.
