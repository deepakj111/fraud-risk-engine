# Design notes

These notes record what I'm building, why each choice was made, and what I'll
measure to check it. Sections get updated as results come in; the decision log
at the end keeps the history.

## Problem

A card-not-present payment needs one of three answers before the authorization
times out: approve, send to manual review, or decline. The risk check gets a
small slice of that window, so I'm budgeting p99 under 30 ms for the scoring
service, measured at its HTTP boundary.

The goal is not the highest AUC. It's the lowest total cost: fraud that gets
through, good customers who get declined, and analyst time spent on reviews,
with a fixed review team that can only look at a small share of traffic.

## Data

IEEE-CIS Fraud Detection (Vesta, Kaggle 2019).

| file | rows | columns |
|---|---|---|
| train_transaction.csv | 590,540 | 394 |
| train_identity.csv | 144,233 | 41 |

About 3.5% of transactions are fraud. Identity data exists for roughly a quarter
of them, so the join is a LEFT join on `TransactionID`. `TransactionDT` is a
seconds offset from an unknown start, covering about six months. The Kaggle test
files continue later in time but have no public labels; I use them only for the
unlabeled drift replay.

The data isn't redistributed here. `make data` downloads it with the Kaggle CLI,
which requires accepting the competition rules first.

One detail shapes most of the evaluation design. Vesta's labeling marks a
transaction with a reported chargeback as fraud, and also marks later
transactions linked to the same card, account, email, or address as fraud. Fraud
is therefore clustered by customer.

## Evaluation setup

A random K-fold split on this data overstates performance for two reasons. The
feature distributions shift over the six months, and the clustered labels mean
the same customer lands on both sides of a random split, so the model can score
well by recognising customers it has already seen labeled.

I split by day (`TransactionDT // 86400`):

| split | days | used for |
|---|---|---|
| train | 0-119 | fitting |
| valid | 120-149 | early stopping, feature and hyperparameter choices |
| calib | 150-164 | fitting the calibrator, choosing decision thresholds |
| test | 165-182 | reported numbers, read once per final candidate |

Boundaries live in `config.toml`.

Test metrics are reported twice: on all test transactions, and on transactions
whose reconstructed customer key (see Features) never appears in train. The gap
between the two shows how much of the score comes from recognising known
customers.

Chargebacks arrive weeks after the transaction, so a model retrained on day 120
wouldn't yet know the labels for the last few weeks before it. I'll train once
with full labels and once with labels masked for the final 30 days of train, and
report the difference.

Metrics: PR-AUC and ROC-AUC for ranking; recall at a fixed false positive rate;
share of fraud dollars caught; Brier score and expected calibration error; and
the one I choose models by, expected cost per 1,000 transactions under the
decision policy below.

## Features

Raw columns: amount, product code, card fields, address, email domains, the
`C`, `D` and `M` groups, a reduced set of `V` columns, and identity fields.

`D` columns count days since some event (card first seen, last transaction, and
so on). Subtracting them from the transaction day turns them into dates that stay
constant for a customer, which makes them far more stable over time.

Customer key: `card1 + addr1 + (day - D1)`. This approximates a customer
identity and is the key the Kaggle community converged on. I use it only to
group aggregates, never as a model input by itself.

Point-in-time aggregates per `card1` and per customer key:
- transaction count and amount sum over the last 1 hour, 24 hours, and 7 days
- time since the previous transaction
- amount relative to that entity's running mean
- distinct devices and email domains over 7 days

Every aggregate uses only transactions strictly before the current one. There
are no label-based aggregates (such as a customer's prior fraud count), because
at scoring time the recent labels don't exist yet.

The 339 `V` columns are heavily redundant and fall into groups that share the
same missing-value pattern. I keep a few representatives per group, chosen by
correlation, and check the effect on validation PR-AUC and on inference time.

Offline, features are defined in DuckDB SQL (`sql/`) using window functions over
Parquet. Online, the API keeps rolling per-entity state in Python
(`online.py`). Two implementations of the same definitions is a training/serving
skew risk, so a test replays a window of transactions through both and requires
identical outputs.

## Model

LightGBM, binary objective, early stopping on the valid split.

Before it, three baselines evaluated the same way: approve everything (the cost
of doing nothing), a simple amount rule, and logistic regression on about 20
features. If LightGBM doesn't beat logistic regression by an amount that matters
in dollars, that's the result.

Class imbalance: 3.5% positives is manageable for gradient boosting. I don't
resample; SMOTE interpolates between rows, which makes little sense with this
many missing values and categorical fields. I compare training unweighted against
`scale_pos_weight`. Weighting distorts the predicted probabilities, so the
comparison is made after calibration, on expected cost.

## Calibration

The policy multiplies probabilities by dollar amounts, so the probabilities need
to mean what they say. I fit Platt scaling and isotonic regression on the calib
split, pick one by log loss on a time-ordered split within calib, and report a
reliability diagram and expected calibration error on test.

At serving time, isotonic calibration is a lookup: stored breakpoints applied
with `np.interp`. That keeps scikit-learn out of the serving image. A test
checks the serving version against the training version.

## Decision policy

Cost of each action, by true outcome:

| action | fraud | legitimate |
|---|---|---|
| approve | amount + chargeback fee | 0 |
| review | review cost + (1 - reviewer catch rate) x (amount + fee) | review cost + customer friction |
| decline | 0 | share of amount lost (margin, churn) |

For each transaction, with calibrated probability p, the policy picks the action
with the lowest expected cost. Reviews are capped at a share of daily volume.
When the cap is hit, the reviews kept are the ones that save the most compared to
the next-best action.

The cost numbers (fee, review cost, lost-margin share, catch rate, capacity) are
assumptions, not industry facts, and they're kept in `config.toml`. Since the
decision depends on them, I report a sensitivity table: total cost and action
rates with each assumption halved and doubled.

## Serving

FastAPI with `POST /score` and `GET /healthz`. A request carries the raw
transaction fields. The service validates the request, updates the online state
for that card and customer, builds the feature vector, runs the model, applies
the calibrator and the policy, and returns the score, the action, and the model
version.

The model is exported from LightGBM to ONNX and run with ONNX Runtime. Reasons:
the serving image doesn't need LightGBM, scikit-learn, or pandas; thread count is
explicit (one intra-op thread, which suits single-row requests); and the model is
one file with a fixed input schema. A test requires ONNX and native LightGBM
predictions to match within 1e-5. I'll also benchmark native LightGBM
single-row prediction, and if it's faster I'll report that.

Latency is measured with the same replay client used for drift (below), at a
fixed request rate against a single worker, with the hardware stated. The service
records time per stage (validation, state update, feature build, inference,
policy) so the p99 can be explained, not just reported.

Known limitation: online state lives in the process, so the service runs as one
worker. Running several instances would need the state in a shared store keyed by
entity. I'm not building that, but the state sits behind one small class so the
change would be contained.

## Drift replay

The replay client sends transactions to the API in time order and logs each
request's features, score, and action to Parquet. A monitoring job then builds
weekly Evidently reports against the training window: per-feature drift, score
distribution, and action rates. Labels are joined after a delay to compute the
cost that was actually incurred.

Two replays:
1. The test split, where labels are known. This shows whether drift alerts line
   up with real increases in cost.
2. The Kaggle test files, about a month later and unlabeled. This is the
   realistic case: drift signals are all you have until chargebacks arrive.

Plus one injected shift (for example, scaling amounts for one product code) to
check that the detectors fire and how many days it takes.

The question I care about: many features in this dataset drift steadily (the `D`
and `V` counters in particular) without necessarily hurting the model. I want to
measure which drift signals predict a cost increase instead of assuming every
drift alert matters.

## Not building

- Kafka or another broker. "Real-time" here means scoring each request as it
  arrives, with online state. The replay client is the stream; a broker wouldn't
  change anything this project measures.
- Redis or a feature store product. See the known limitation above.
- Kubernetes, docker-compose, Grafana. One container, one process.
- Hyperparameter search frameworks. Early stopping plus a small manual grid is
  enough to make the point; the interesting decisions are elsewhere.
- Deep learning and graph models. Possibly useful on this data, but a different
  project.

## Open questions

- Whether `onnxmltools` converts LightGBM categorical splits correctly. If the
  parity test fails, the fallback is integer-encoding categoricals and treating
  them as numeric.
- The customer key is an approximation. Some customers will be split across keys
  and some merged. The unseen-key slice limits how much this can flatter results.
- `TransactionDT` has no real date, so hour-of-day and weekday features are
  shifted by an unknown offset. Trees don't care about the offset, but I won't
  interpret them as calendar times.

## Decision log

- 2026-12-07: Initial design. Time-based splits with a separate calibration
  window; cost-based three-action policy; LightGBM to ONNX behind FastAPI;
  in-process online state; replay client shared between latency benchmark and
  drift replay.
