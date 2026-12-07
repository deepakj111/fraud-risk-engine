# Design notes

What I'm building and why, plus what I'll measure to check each decision. I
update sections as results come in; the decision log at the end keeps the
history.

## Problem

A card-not-present payment gets one of three answers before the authorization
times out: approve, send to manual review, or decline. The risk check is a small
part of that window, so the scoring service has a budget of 30 ms at p99,
measured at its HTTP boundary.

I pick models by total cost: fraud that gets through, good customers who get
declined, and analyst time spent on reviews. The review team is fixed and can
look at about 1% of traffic. AUC is reported, but it doesn't decide anything.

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
public labels. I use them only for the unlabeled drift replay.

The data isn't redistributed here. `make data` downloads it with the Kaggle CLI,
which requires accepting the competition rules first.

Vesta's labeling rule matters for everything below. A transaction with a
reported chargeback is fraud, and so are later transactions linked to the same
card, account, email, or address. Fraud labels are clustered by customer.

## Evaluation setup

A random K-fold split overstates performance on this data for two reasons. Feature
distributions shift over the six months. And because labels cluster by customer,
the same customer lands on both sides of a random split, so the model can score
well by recognising customers it has already seen labeled as fraud.

I split by day (`TransactionDT // 86400`):

| split | days | used for |
|---|---|---|
| train | start to 119 | fitting |
| valid | 120 to 149 | early stopping, feature and hyperparameter choices |
| calib | 150 to 164 | fitting the calibrator |
| test | 165 to end | reported numbers, read once per final candidate |

Boundaries live in `config.toml`.

Test metrics are reported twice: on all test transactions, and on transactions
whose customer key (see Features) never appears in train. The gap between the two
shows how much of the score comes from recognising known customers.

Chargebacks arrive weeks after the transaction, so a model trained on day 120
wouldn't know the labels of the last few weeks. I'll train once with all labels
and once with the final 30 days of train dropped from the training rows. Those
rows still count toward the aggregates of later transactions, since their
features would have been known even though their labels weren't.

Metrics:
- ranking: PR-AUC, ROC-AUC, recall at 1% false positive rate
- money: share of fraud dollars caught, expected cost per 1,000 transactions
- calibration: Brier score, expected calibration error

Expected cost per 1,000 transactions under the decision policy below is the one
I choose models by.

## Features

Raw columns: amount, product code, card fields, address, email domains, the
`C`, `D` and `M` groups, a reduced set of `V` columns, and identity fields.

Most `D` columns look like day counts since some event, such as the card first
being seen. Subtracting them from the transaction day should turn them into dates
that stay constant for a customer. I'll check which columns behave that way
during EDA and only convert those.

Customer key: `card1 + addr1 + (day - D1)`, the approximate customer identity
used by the top Kaggle solutions. I use it only to group aggregates, never as a
model input by itself.

Point-in-time aggregates per `card1` and per customer key:
- transaction count and amount sum over the last 1 hour, 24 hours, and 7 days
- time since the previous transaction
- amount relative to that entity's running mean
- distinct devices and email domains over 7 days

Transactions are ordered by `TransactionDT`, with `TransactionID` breaking ties,
and each aggregate sees only transactions earlier in that order. The replay sends
transactions in the same order, so offline and online agree on what "before"
means when two transactions share a timestamp. There are no label-based
aggregates (such as a customer's prior fraud count), because at scoring time the
recent labels don't exist yet.

The 339 `V` columns are heavily redundant and fall into groups that share the
same missing-value pattern. I keep a few per group, chosen by correlation, and
check the effect on validation PR-AUC and on inference time.

Offline, features are defined in DuckDB SQL (`sql/`) with window functions over
Parquet. Online, the API keeps rolling per-entity state in Python (`online.py`).
Having two implementations of the same definitions invites training/serving skew,
so a test replays a window of transactions through both and requires identical
outputs.

## Model

LightGBM, binary objective, early stopping on the valid split.

Three baselines come first, evaluated the same way: approve everything (the cost
of doing nothing), a rule on amount, and logistic regression on about 20
features. If LightGBM doesn't beat logistic regression by an amount that matters
in dollars, that's the result.

Class imbalance: 3.5% positives is manageable for gradient boosting. I don't
resample. SMOTE interpolates between rows, which makes little sense with this
many missing values and categorical fields. I compare training unweighted against
`scale_pos_weight`. Weighting distorts predicted probabilities, so the comparison
is made after calibration, on expected cost.

## Calibration

The policy multiplies probabilities by dollar amounts, so a predicted 0.2 has to
mean fraud about 20% of the time. I compare Platt scaling and isotonic regression
by fitting on the first part of calib and scoring log loss on the rest, then refit
the winner on all of calib. Test gets a reliability diagram and expected
calibration error.

At serving time, isotonic calibration is a lookup: stored breakpoints applied
with `np.interp`. That keeps scikit-learn out of the serving image. A test checks
the serving version against the training version.

## Decision policy

Cost of each action, by true outcome:

| action | fraud | legitimate |
|---|---|---|
| approve | amount + chargeback fee | 0 |
| review | review cost + (1 - reviewer catch rate) x (amount + fee) | review cost + customer friction |
| decline | 0 | share of amount lost (margin, churn) |

With calibrated probability p and the amount, each action has an expected cost,
and the policy picks the cheapest. There are no tuned thresholds: the cut-offs
follow from the cost numbers, and they move with the amount. A $2,000 transaction
gets reviewed at a lower p than a $20 one.

Review capacity needs one extra rule. Offline, it's easy to rank a whole day and
keep the top 1% for review, but the live service has to decide each request as it
arrives. So a transaction only goes to review when reviewing it saves at least
some minimum over the next-best action. I set that minimum on calib so that
reviews come to 1% of volume. On test I report the review rate it actually
produces, since drift can push it over capacity.

The cost numbers (fee, review cost, lost-margin share, catch rate, capacity) are
assumptions, not industry facts, and live in `config.toml`. The decisions depend
on them, so I report a sensitivity table: total cost and action rates with each
assumption halved and doubled.

## Serving

FastAPI with `POST /score` and `GET /healthz`. A request carries the raw
transaction fields. The service validates the request, builds the feature vector
from the online state, runs the model, applies the calibrator and the policy,
updates the state with this transaction, and returns the score, the action, and
the model version.

The model is exported from LightGBM to ONNX and run with ONNX Runtime. Reasons:
the serving image doesn't need LightGBM, scikit-learn, or pandas; thread count is
explicit (one intra-op thread suits single-row requests); and the model is one
file with a fixed input schema. A test requires ONNX and native LightGBM
predictions to match within 1e-5. I'll also benchmark native LightGBM single-row
prediction, and if it's faster I'll report that.

Latency is measured by the same replay client used for drift. It sends requests
on a fixed schedule (200 per second) whether or not earlier ones have returned.
Waiting for each response before sending the next would hide queueing delay and
make p99 look better than it is. One worker, hardware stated with the results.
The service records time per stage (validation, feature build, inference, policy,
state update) so the p99 can be explained, not just reported.

Known limitation: online state lives in the process, so the service runs as one
worker. Several instances would need the state in a shared store keyed by entity.
I'm not building that, but the state sits behind one small class so the change
would be contained.

## Drift replay

The replay client sends transactions to the API in time order and logs each
request's features, score, and action to Parquet. A monitoring job builds weekly
Evidently reports against the training window: per-feature drift, score
distribution, and action rates. Labels are joined after a delay to compute the
cost actually incurred.

Two replays:
1. Days 120 to the end of the labeled data, about nine weeks the model wasn't
   trained on. Labels are known, so I can check whether drift alerts line up
   with real increases in cost. (The test split alone is under three weeks, too
   short for weekly windows.)
2. The Kaggle test files, six months that start about a month later, unlabeled.
   This is the realistic case: drift signals are all you have until chargebacks
   arrive.

Plus one injected shift (for example, scaling amounts for one product code) to
check that the detectors fire and how many days it takes.

Many features in this dataset drift steadily, the `D` and `V` counters in
particular, and that doesn't necessarily hurt the model. I want to measure which
drift signals predict a cost increase instead of assuming every drift alert
matters.

## Not building

- Kafka or another broker. "Real-time" here means scoring each request as it
  arrives, with online state. The replay client is the stream; a broker wouldn't
  change anything this project measures.
- Redis or a feature store product. See the known limitation above.
- Kubernetes, docker-compose, Grafana. One container, one process.
- Hyperparameter search frameworks. Early stopping plus a small manual grid is
  enough here; the decisions that matter are elsewhere.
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
- 2026-12-07: Review capacity enforced online by a minimum-saving rule set on
  calib, instead of ranking a whole day after the fact. Feature ordering ties
  broken by `TransactionID`. Labeled drift replay widened from the test split to
  days 120 onward. Load generation runs on a fixed schedule so queueing delay
  shows up in p99.
