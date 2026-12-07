# Design notes

What I'm building and why. The decision log at the end records changes.

## Problem

A US online merchant scores each card-not-present order at checkout: approve,
hold for manual review, or decline. The merchant carries the chargeback on
approved fraud, so its costs set the policy. The score sits on the checkout
path, so I assume a budget of 30 ms at p99, measured from the client.

The losses are real and sit where this system sits. The Nilson Report puts
worldwide card fraud losses at $33.4 billion in 2024, with the US carrying 42%
of losses on 26% of card volume
([Nilson](https://nilsonreport.com/articles/card-fraud-losses-worldwide-2024/)),
and attributes most US losses to card-not-present fraud. Fraud is only part of
the bill: a declined good order is lost revenue, and some of those customers
don't return. Card networks add a hard limit. From April 2026, a US merchant
whose fraud reports plus disputes exceed 1.5% of its Visa card-not-present
transactions in a month, with at least 1,500 of them, is classed as excessive
under Visa's Acquirer Monitoring Program
([fact sheet](https://corporate.visa.com/content/dam/VCOM/corporate/visa-perspectives/security-and-trust/documents/visa-acquirer-monitoring-program-fact-sheet-2025.pdf)).

I pick models by total cost: fraud that gets through, good customers who get
declined, and analyst time spent on reviews. I assume a review team that can
look at 1% of orders. Merchant Risk Council surveys from 2014 and 2016 put manual
review at 8 to 15% of orders
([MRC 2017](https://www.slideshare.net/slideshow/mrc-2017-global-payments-survey/74332220)),
so 1% is a small team and the queue limit binds. Success means beating the
cheapest baseline on cost per 1,000 orders by more than the uncertainty, within
review capacity, and saying whether that policy stays under Visa's 1.5% line.
AUC is reported, but it doesn't decide anything.

I model the merchant, not a payment guarantor, although the data comes from a
guarantor (see Data). The two disagree on one number: a declined good order
costs the merchant its margin, but costs a guarantor only its fee, so a
guarantor would decline much more readily. The false-decline share in
`config.toml` is the merchant's.

## Prior work

No single method here is new. What I follow:
- The policy is Bayes minimum risk with costs that depend on the order: take the
  action with the lowest expected cost given a probability and the amount.
  [Bahnsen et al. (2013)](https://orbilu.uni.lu/handle/10993/10602) applied it
  to card fraud and reported lower cost than fixed thresholds.
- [Dal Pozzolo et al. (2017)](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf)
  showed, on more than 75 million e-commerce transactions, that labels arrive
  late and that the recent ones come only from alerts analysts checked. That is
  why I simulate label delay and compute cost on observable labels.
- The ULB and Worldline
  [handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/)
  (Le Borgne et al., 2022) evaluates against a fixed daily number of alerts that
  investigators can check, the same constraint as the review capacity here.
- Stripe described letting a random share of would-be blocks through, so it can
  estimate what blocked orders would have done
  ([Manapat, 2015](https://www.infoq.com/presentations/stripe-ml-models-fraud)).
  I don't build it (see Not building), but it's the standard answer to selective
  labels.
- Commercial tools make the same three-way call: Stripe Radar blocks high-risk
  payments and sends elevated-risk ones to a review queue
  ([docs](https://docs.stripe.com/radar/reviews)).

Public IEEE-CIS work mostly optimizes AUC, often on a random split. Public fraud
API projects mostly wrap a classifier in a service without a decision policy. I
haven't found one that combines a time split, calibration, a capacity-limited
cost policy, tested offline/online feature parity, and drift measured in
dollars on one real dataset. Doing those together, with measurements, is the
work.

## Data

IEEE-CIS Fraud Detection (Vesta, Kaggle 2019).

| file | rows | columns |
|---|---|---|
| train_transaction.csv | 590,540 | 394 |
| train_identity.csv | 144,233 | 41 |

About 3.5% of transactions are fraud. Identity data exists for about a quarter
of them (LEFT join on `TransactionID`). `TransactionDT` is a seconds offset from
an unknown start, covering about six months. The Kaggle test files cover the
next six months, after a gap of about a month, with no public labels; I use them
only for drift replay.

Vesta guarantees card-not-present payments for merchants, starting in telecom,
so this is a guarantor's book across many merchants, not one shop's orders. At
3.5% fraud it's a high-risk book: approving everything would put a merchant at
more than twice Visa's 1.5% line. The competition doesn't say whether orders
Vesta declined are in the data. If they aren't, the model learns only from what
an earlier system let through, and its scores on the orders that system blocked
are untested.

Vesta labels a transaction with a reported chargeback as fraud, along with later
transactions linked to the same card, account, email, or address. So fraud
labels cluster by customer, and some labeled transactions never had a
chargeback of their own.

Other public sets each miss something I need. The ULB credit card data covers
two days with PCA-transformed features: too short for drift, and no fields to
build customers from. PaySim is simulated mobile money. Feedzai's
[Bank Account Fraud](https://github.com/feedzai/bank-account-fraud) suite is
generated from account-opening applications, not purchases, though its age and
income columns make it the set for fairness work. IEEE-CIS has real
transactions in time order, fields to reconstruct customers, and a later
unlabeled period. It's heavily used, and leaderboard AUCs use a different split
and aren't comparable.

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
- money: expected cost per 1,000 transactions, approval rate, share of fraud
  dollars caught, false-decline rate
- network limit: approved fraud as a share of approved orders, a lower bound on
  Visa's ratio, which also counts non-fraud disputes the data doesn't have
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

The table prices each order on its own, which misses two things. A small
approved fraud that is a card test ahead of a larger one costs more than it
says. And Visa's ratio counts orders, not dollars: the cost policy approves
small frauds because declining them saves little, yet each counts toward the
1.5% line as much as a large one. I measure the ratio on calib. If it's over
the line, I add one parameter there, a probability above which every order is
declined whatever its amount, set to the highest value that brings the ratio
under, and report both policies on test, so the price of the constraint is a
number.

All cost numbers are my assumptions, in `config.toml`. Processor chargeback
fees I found run from $15 to about $100, so the $20 fee is near the low end. A
sensitivity table shows total cost and action rates with each assumption halved
and doubled (the catch rate through its miss rate, since 0.9 can't double).

## Payments rules and regulation

What applies to the US merchant modeled here, and what would change elsewhere.

3-D Secure is optional in the US. A successful challenge moves liability for
fraud chargebacks to the issuer, and some shoppers abandon at the challenge. It
would be a fourth action, with near-zero fraud cost and an abandonment cost on
good orders. IEEE-CIS has no challenge outcomes, so the abandonment rate would be
a guess, and I leave the action out. In the EEA, PSD2 requires strong
authentication for most online card payments, and a provider may skip it on
low-risk orders only while its fraud rate stays under 0.13% for orders up to
€100 and 0.06% up to €250
([EBA Q&A](https://www.eba.europa.eu/single-rule-book-qa/-/qna/view/publicId/2018_4034)).
There the policy would need the challenge action and a fraud-rate constraint,
which is a different project.

PCI DSS: a real service would receive processor tokens, not card numbers, and
the drift-mode request logs would fall in scope if they held card data.
IEEE-CIS card fields are already anonymized.

Automated decisions about people: declining a purchase isn't a credit decision,
so US adverse-action rules for credit don't apply. Under GDPR, a decision based
solely on automated processing with a significant effect gives the customer a
right to human intervention and an explanation
([Art. 22](https://gdpr-text.com/en/read/article-22/)); the review path and
reason codes for reviewed orders would be where that starts. The EU AI Act lists
credit scoring as high-risk but excludes systems used to detect financial fraud
([Annex III](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3)).

Fairness: IEEE-CIS has no protected attributes, so I can't measure disparate
impact, and email domain, device, and address can act as proxies. The
false-decline splits by product code and identity presence are the only slices
the data allows.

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
class to contain that change.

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

The policy's cut-offs are right only while calibration holds, so on the labeled
replay I also track, each week, mean predicted probability against the observed
fraud rate (overall and by amount band) and the approved-fraud ratio against
the 1.5% line. Some features, such as `D` columns converted to dates, drift by
construction without hurting the model. I want to measure which signals predict
a cost increase. My guess is that calibration drift will track cost more closely
than feature drift; nine weeks can test that for this data, not establish a
rule.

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
- A 3-D Secure challenge action (see Payments rules and regulation).
- An analyst-editable rules layer (allow and block lists). Real systems have
  one in front of the model; here it would be a config file with nothing to
  measure.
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
- Whether orders Vesta declined are in the data, and how many labeled frauds
  were propagated rather than charged back. Neither can be read from the data,
  and both bias cost: the first toward orders an earlier system approved, the
  second toward more chargebacks than a merchant would see.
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
- 2026-12-07: US merchant only, not a guarantor, since the two price a false
  decline differently. Visa's 1.5% monthly fraud-and-dispute ratio reported
  against the policy, with a decline cap set on calib if it's exceeded.
  Approval rate added. Weekly calibration tracked in the labeled replay. 3-D
  Secure left out for lack of challenge data. Prior work, dataset selection
  effects, and payments rules written down.
