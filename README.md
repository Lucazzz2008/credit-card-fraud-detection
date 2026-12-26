# Credit Card Fraud Detection

How many fraudulent transactions can a model flag, and how many legitimate
payments would someone have to review to catch them?

This project uses the public, anonymized ULB credit card fraud dataset to
study that trade-off. The planned demo will replay transactions, score them
before revealing their labels, and show how the alert threshold affects results.

**Phase 3 · We have selected a review policy.** The [final comparison](notebooks/14_final_policy.ipynb)
tests eight models on the same 47,445 validation payments. We chose
**class-weighted logistic regression with standardized raw amount** and
an immediate review cutoff. On that shift, 54 of 55 alerts were fraud.
The model missed 42 of the 96 frauds. The later test period remains reserved.

## Which rule will the simulator use?

1. Standardize V1–V28 and the raw amount with the statistics learned
   during the first 24 hours. Keep repeated payments. Omit the zero flag.
2. Calculate the linear score with `model.decision_function(inputs)`.
   Send the payment for review if the score is **at least 22.531001471982407**.
   The [decision code](src/fraud_detection/policy.py) uses the full margin
   before the sigmoid. This score has no percentage interpretation.
3. Flag every qualifying payment as it arrives. Report the number of
   alerts and any excess over **83 per 12 hours**. A shift with 90 qualifying
   payments produces 90 alerts and 7 excess reviews. Each alert requests
   human review. The simulator never automatically declines a payment.

We searched cutoffs that produced at most 83 alerts on validation.
Equal scores must receive the same decision. The midpoint between the
55th and 56th margins reproduces the winning queue on this shift.
Future shifts can have different score distributions and workloads.

| Model at its best validation cutoff | Alerts | Frauds caught | False alerts | Estimated savings |
| --- | ---: | ---: | ---: | ---: |
| Five class-weighted logistic variants, tied | 55 | 54 | 1 | 915.535 |
| Random Forest | 37 | 35 | 2 | 897.480 |
| Amount-weighted logistic | 51 | 49 | 2 | 807.925 |
| Original logistic | 44 | 44 | 0 | 717.525 |

All five leaders selected the same 55 payments. At 83 reviews both raw
versions caught 72 frauds and the other three caught 70. The zero flag
made no difference to either raw queue, so we kept the 29-feature version.

![Estimated savings at attainable validation cutoffs peak at 55 reviews for raw logistic regression and 37 for Random Forest](reports/figures/final-policy.png)

The selected rule achieved **98.18% precision** (54/55), **56.25% recall**
(54/96) and **29.51% amount recall** (3,091.07/10,475.63). With hypothetical
50% prevention, 10 per review and 80 extra per false alert, estimated
savings were `0.50 × 3,091.07 − 55 × 10 − 1 × 80 = 915.535` units.
The margin over the forest was just 18.055 units. Lowering the extra
penalty to 60 puts the forest ahead. We selected and measured the rule
on one validation shift, so these numbers may be optimistic.

## Which amount features helped?

The [feature experiment](notebooks/11_amount_features.ipynb) fits five
class-weighted logistic models. All keep the same 28 anonymized components.
One omits amount entirely. Four others compare standardized raw and log
amounts with and without a separate flag for zero.

- At **55 reviews**, all five selected the same 54 frauds and one
  legitimate payment.
- At **83 reviews**, either raw version caught 72 frauds. Both log versions
  and the model without amount caught 70. Adding the zero flag changed
  neither queue at these two budgets.
- At other budgets the direction sometimes reversed. The raw version
  without the flag is the one used in the final policy. The
  original log amount and zero flag remain the reference in the next two
  experiments.

![Changing the amount scale and adding the zero flag have different effects by budget](reports/figures/amount-features.png)

## Why did one payment receive a high score?

The [score explanation](notebooks/12_explaining_a_score.ipynb) follows
an invented payment through a fitted logistic pipeline. Each transformed
feature contributes its value times its weight to the linear total.
Changing only standardized V17 from −2 to +2 moves the score from 0.54477
to 0.38200. We cannot attribute a merchant or customer behavior to V17.

![Contributions to an invented payment's logistic score before the sigmoid](reports/figures/score-explanation.png)

The [explanation helper](src/fraud_detection/explanations.py) reconstructed
the linear totals of all 47,445 validation payments within an absolute
tolerance of `1e-10`. It uses no labels. The output is a model score whose
probability interpretation needs separate calibration.

## How stable were the alerts across time?

The [time comparison](notebooks/13_time_stability.ipynb) freezes the model
and reviews 18 payments in each consecutive four-hour block. During the
first block, precision was 18/18 (100%) and recall was 18/52 (34.62%).
In the last block, the model caught 13/21 frauds (61.90%) but flagged
only 23.90% of their value.

![Frauds caught and missed in three windows with count and amount recall](reports/figures/time-stability.png)

Pooling the same 54 slots at the end of the shift caught 53 frauds,
compared with 48 in three separate queues. The pooled queue flagged
752.25 less in fraud value and required waiting until the full shift
ended. The data cannot measure the cost of that delay. Three blocks are
too few to establish persistent drift.

## Should we use all 83 review slots?

The [budget experiment](notebooks/08_review_budget.ipynb) compares four
rankings on the same 47,445 validation payments. The [Python code](src/fraud_detection/review.py)
sorts each ranking once, then sums fraud amounts and counts for every queue
size from zero through 83. For this example, assume that 50% of flagged
fraud value can be prevented, each review costs 10 and each false alert
costs another 80. The data contain no measured savings or handling costs.

| Model | Best queue size | Caught | False alerts | Estimated savings vs. no reviews |
| --- | ---: | ---: | ---: | ---: |
| Class-weighted logistic | 55 | 54 | 1 | 915.535 |
| Random Forest | 37 | 35 | 2 | 897.480 |
| Amount-weighted logistic | 51 | 49 | 2 | 807.925 |
| Original logistic | 44 | 44 | 0 | 717.525 |

![Estimated savings peak at different review counts for each model](reports/figures/review-budget.png)

The 55-review queue flagged 3,091.07 in fraud amount. Its estimated
savings are `0.50 × 3,091.07 − 55 × 10 − 1 × 80 = 915.535`. Lowering the
extra cost to 60 shifts the lead to Random Forest with 68 reviews.
We selected and measured these peaks on one 12-hour window. That can
overstate how well the choices would work on a future shift.

## When is an extra false alert worth it?

The [review cost notebook](notebooks/07_review_costs.ipynb) starts with a
smaller queue of **50 reviews**. Random Forest flagged 550.29 more fraud
value than class-weighted logistic regression, but sent five more legitimate
payments to review. How much could each extra false alert cost before that
advantage disappears?

Assume all fraud value is at risk, intervention prevents **50%** of the
flagged fraud amount and each review costs **10**. We use the dataset's
amount units throughout. The [cost calculation](src/fraud_detection/costs.py)
adds the remaining fraud loss, the bill for all reviews and a separate
penalty for each false alert. These rates are hypothetical. The data
contain no measured intervention outcomes or handling costs.

The two models tie at `0.50 × 550.29 ÷ 5 = 55.029` per false alert.
At that price, **amount-weighted logistic regression costs 16.726 less
than either**. The lowest line in the chart shows which of the four models
has the lowest estimated total cost at each price.

![At 50 reviews, the lowest estimated cost shifts from Random Forest to amount weighting at 50.8475 and to class weighting at 71.755 per false alert](reports/figures/review-costs-50.png)

At **80 extra per false alert**, class weighting costs least among these
models at both 50 and 83 reviews. Using the extra 33 slots catches 21 more
frauds and adds 12 false alerts. The additional 1,290 in handling costs
exceeds the estimated 798.90 in extra prevention by **491.10**.

## Which model makes the best use of 83 reviews?

The [guided comparison](notebooks/06_weighting_and_random_forest.ipynb)
ranks the same 47,445 validation payments for each model and selects the 83
highest scores. That capacity matches the original model at 0.20 in notebook
05. We rank before rounding and break ties in input order. This simulates
a review queue after a 12-hour shift. A live decision would require a rule
that can operate before the rest of the shift is known.

| Model at 83 reviews | Caught | Missed | False alerts | Precision | Recall | F1 | Fraud amount flagged | Amount recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original logistic | 64 | 32 | 19 | 77.11% | 66.67% | 0.7151 | 3,739.08 | 35.69% |
| Class-weighted logistic | 70 | 26 | 13 | 84.34% | 72.92% | 0.7821 | 4,304.25 | 41.09% |
| Amount-weighted logistic | 62 | 34 | 21 | 74.70% | 64.58% | 0.6927 | 3,783.18 | 36.11% |
| Random Forest | 67 | 29 | 16 | 80.72% | 69.79% | 0.7486 | 4,181.46 | 39.92% |

![At 83 reviews, class weighting leads on case count and flagged fraud amount](reports/figures/model-comparison-83.png)

All four models use the same training rows and 30 input features. We
compared three separate changes to the original logistic regression.

- **Class weighting** gives each class half of the training weight. At
  83 reviews it added 11 frauds and lost five relative to the original.
- **Amount weighting** keeps the original total training weight of each
  class. Legitimate rows retain weight 1. Each fraud receives
  `0.5 + 0.5 × amount / mean training fraud amount`. This experimental
  rule keeps zero-amount frauds in training.
- **Random Forest** averages the scores of 100 unweighted trees. It had
  the highest average precision across the validation ranking. At 150
  reviews it caught 83 cases versus 81 for class weighting. Section 4.2
  lets you change the review budget without refitting.

These results describe a single validation window. The flagged amounts
measure exposure sent for review. The dataset does not record prevented
losses, recoveries or review costs.

## What did the first model improve?

The [baseline notebook](notebooks/03_baselines_and_metrics.ipynb) evaluates
two simple rules. The [logistic regression notebook](notebooks/04_logistic_regression.ipynb)
fits a model on the first 24 hours and evaluates it on the **same 47,445
validation payments** as both rules. The thresholds were fixed before scoring.

| Validation method | Alerts | Caught | Missed | False alerts | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Most common training label | 0 | 0 | 96 | 0 | Undefined | 0% | 0.0000 |
| Amount > 191.015 | 4,881 | 12 | 84 | 4,869 | 0.246% | 12.50% | 0.0048 |
| Logistic regression at 0.50 | 75 | 59 | 37 | 16 | 78.67% | 61.46% | 0.6901 |

Precision measures the share of alerts that were fraud (59/75). Recall
measures the share of actual frauds caught (59/96). With zero alerts,
precision is undefined. The majority rule achieved **99.80% accuracy**
while missing every fraud in validation.

![Missed fraud and false alerts for all three validation methods](reports/figures/validation-errors.png)

The [pipeline](src/fraud_detection/models.py) learns scaling settings and
fits unweighted, L2-regularized logistic regression using the 30 engineered
features below. It flags scores at or above 0.50. The [evaluation code](src/fraud_detection/evaluation.py)
counts correct decisions, false alerts and misses after scoring. We kept
every repeated record and used no resampling.

The initial rules generated different workloads. We still need to select
a final decision rule. With
only 96 frauds in this validation window, one more catch changes recall
by roughly one percentage point. This short period cannot establish
long-term performance.

## Can we call a score a probability?

The [calibration experiment](notebooks/09_probability_calibration.ipynb)
fits a separate class-weighted model on the first 18 hours, then fits a
sigmoid correction on the next six hours. Both versions face the same
later validation payments. The Brier score, the mean squared error of
the probability forecasts, fell from **0.014231 to 0.001023**.

Both scales selected the same 83 highest-ranked payments. A fixed 0.50
cutoff, however, raised 819 alerts before calibration and 66 after it.
That reduced false alerts from 746 to 13 while catching 20 fewer frauds.
Only four adjusted scores fell between 75% and 85%, so the simulator
should present a model score until we have stronger evidence about
probabilities across time.

![Observed fraud rates and forecasts by score range before and after calibration](reports/figures/calibration.png)

## Did we flag the largest frauds?

The [amount-weighted recall notebook](notebooks/05_amount_weighted_recall.ipynb)
compares two thresholds using the same logistic regression scores. Count
recall gives each fraud equal weight. Amount-weighted recall divides the
sum of flagged fraud amounts by **10,475.63**, the total amount of the 96
validation frauds. Amounts use the original units in the dataset.

| Score threshold | Alerts | Caught | Fraud amount flagged | Count recall | Amount-weighted recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 75 | 59 | 3,479.36 | 61.46% | 33.21% |
| 0.20 | 83 | 64 | 3,739.08 | 66.67% | 35.69% |

Lowering the threshold added five catches totaling 259.72 and three false
alerts. All five additional catches were at or below the training-derived
amount cutoff of 191.015. At 0.20 the model caught only 4 of 12 frauds
above that amount, compared with 60 of 84 at or below it.

![Eight larger frauds represent 25% of missed cases and 91.97% of missed amount](reports/figures/missed-fraud-amount.png)

All eight larger misses scored below 0.01. Lowering the threshold to 0.10
would still miss them. Only 12 larger frauds appeared in these 12 hours,
so this finding needs checking on other periods. The data show the amount
flagged for review. We cannot measure losses prevented or funds recovered.
The 0.20 threshold remains exploratory.

## Preparing payments for modeling

The [preprocessing code](src/fraud_detection/features.py) splits payments by
elapsed time before learning any scaling settings. Matching timestamps stay
together. We keep all zero amounts, large payments and repeated records.

| Window | Elapsed time | Records | Purpose |
| --- | --- | ---: | --- |
| Training | Before hour 24 | 144,786 | Learn preprocessing settings and fit models |
| Validation | From hour 24 to just before 36 | 47,445 | Compare candidate models and alert thresholds |
| Test | From hour 36 through the end | 92,576 | Reserve for final evaluation |

We set aside `Class` as the answer and use `Time` only to form the windows.
The inputs are `V1` through `V28` and `Amount`. The original PCA transformation
is unavailable, so we cannot verify its fitting window. Our own scalers
learn only from training inputs.

- **Baseline representation.** Standardize each of the 29 inputs by
  subtracting its training mean and dividing by its training standard deviation.
- **Candidate representation.** Replace the amount with `ln(1 + Amount)`
  before scaling. Add a separate unscaled flag for an amount of exactly zero.
  This gives 29 continuous columns and one binary column.

The [preprocessing notebook](notebooks/02_preprocessing_and_features.ipynb)
checks the math against scikit-learn and reproduces the same
features for an invented payment alone and in a batch. Validation inputs
pass through the fitted transformer. The [feature comparison](notebooks/11_amount_features.ipynb)
changes one amount feature at a time while holding review capacity fixed.

## Dataset and first findings

The [ULB dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
contains two days of European card transactions from September 2013. The
Machine Learning Group at Université Libre de Bruxelles and Worldline are the
research partners behind this dataset. Kaggle lists the Open Database License
for the database and the Database Contents License for its contents. Obtain
the CSV from the source. This repository contains code and aggregate findings.

| Check | Result |
| --- | ---: |
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 (0.1727%) |
| Rows identical to an earlier row | 1,081 |
| Missing or infinite values | 0 |

Calling every transaction legitimate would give **99.83% accuracy and zero
fraud recall** across the full file. This descriptive calculation from the
[initial audit](notebooks/01_data_exploration.ipynb) uses a different
denominator from the validation results above.

### Would removing repeated rows affect both classes equally?

![Extra copies account for 0.37% of legitimate rows and 3.86% of fraud rows](reports/figures/repeat-rates.png)

Across the full file, 773 groups contain 1,854 records that match on all 31
fields, including the label. Keeping one row per group would exclude 1,062
legitimate records and 19 of the 492 fraud records. Those 19 extra fraud
records come from 11 pairs, one group of four and one group of six.
Without transaction IDs, we cannot tell whether identical rows represent
separate payments. **The main analysis keeps all rows.**

The [training sensitivity experiment](notebooks/10_duplicate_sensitivity.ipynb)
also fits a class-weighted model on a copy with 550 extra first-day rows
excluded, including nine labeled fraud. Both models face every validation
row. Their top 55 and top 83 queues match exactly in membership, but
average precision falls from 0.80244 to 0.79186 when training groups count
once. At 60 reviews this change loses one fraud and at 72 it gains one.

![Repeat rates in training and changes in fraud catches for budgets from 50 through 83](reports/figures/duplicate-sensitivity.png)

### What can small payments tell us?

After the file-wide audit, exploratory analysis focused on the first 24 elapsed
hours. Of the 281 fraud records in that window, 141 had amounts below 10
(50.18%). Among all 48,397 payments below 10, just 141 carried a fraud label
(0.29%). A rule that flagged every small payment would generate many false
alerts. Later hours are reserved for chronological validation and testing.

**Does that conclusion depend on repeats?** Counting each identical group
once would change the first-day share of fraud amounts below 10 from
50.18% (141 of 281) to 49.26% (134 of 272). “About half” holds up under
either approach. A claim that most frauds were below 10 would depend on
how we counted them.

### How do the anonymized features relate to fraud?

![The mean of V17 falls from legitimate to fraud records while the mean of V11 rises](reports/figures/correlation-direction.png)

Fraud is coded as 1. The negative correlation for V17 means its average is
lower for fraud records. V11 has a positive correlation and a higher average
for fraud records. The values describe associations in the first 24 hours.
The anonymization limits how we can explain them in business terms.

### Would an unusually high amount be a useful alert on its own?

In the first 24 hours, the Pearson correlation between amount and the fraud
label was +0.005. A near-zero linear correlation can still coexist with
differences at the extremes. To investigate the upper end, we flagged amounts
above the third quartile plus 1.5 times the interquartile range (191.015).

| First-day question | Result |
| --- | ---: |
| How many alerts would be fraud? | 49 of 16,075 (0.305% precision) |
| How many frauds would we catch? | 49 of 281 (17.44% recall) |
| How many legitimate payments would go to review? | 16,026 |
| How many frauds would we miss? | 232 |

This is a descriptive exercise on the same period used to calculate the
cutoff. The rule would miss most frauds, and deleting every large amount
would discard 49 known fraud examples.

### What the simulator can show

- `Time` measures seconds since the first transaction. It does not identify
  local time of day. `Amount` is the transaction value.
- `V1` through `V28` are components produced by principal component analysis
  (PCA). The original feature meanings and transformation are unavailable.
- `Class` is the answer we want to predict, with 1 for fraud and 0 for a
  legitimate payment. It must never enter the model as an input.

The demo will replay complete feature rows from a reserved set after evaluation.
No cardholder ID links these records. A separate teaching example will use
fictional spending histories to illustrate how context could help. Those
histories will have no effect on model scores or explanations.

## Run the project checks

These commands use Python 3.14 and a macOS or Linux shell. No dataset or API
key is required.

```bash
git clone https://github.com/Lucazzz2008/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The first test verifies that Python imports `fraud_detection` from this
checkout. The `-e .` entry in `requirements.txt` installs the package in
editable mode, so changes in `src/` take effect on the next run.

For later sessions, open the project root and run `source .venv/bin/activate`.
To check which interpreter is active, run `python -c "import sys; print(sys.executable)"`.
The path should end in `.venv/bin/python`. If VS Code shows a different
interpreter, use **Python: Select Interpreter** and choose the project’s
`.venv`.

### Inspect a local copy of the data

Download and extract `creditcard.csv` from the Kaggle listing above. Place it
in `data/raw/`, which Git ignores, and run this command from the project root
with the environment active.

```bash
python -m fraud_detection.data
```

The command validates the 31 columns, numeric values and class labels, then
prints an aggregate report. It leaves the CSV unchanged. The tests use
invented rows and run without a dataset.

### Run the guided notebooks

1. In VS Code, install the Python and Jupyter extensions. Each lesson runs
   independently with the same local CSV.
   - [01 · Exploration](notebooks/01_data_exploration.ipynb) investigates class
     imbalance, repeated payments and first-day patterns.
   - [02 · Preprocessing and features](notebooks/02_preprocessing_and_features.ipynb)
     works through scaling. Try changing `practice_amount` in section 6.1.
   - [03 · Baselines and metrics](notebooks/03_baselines_and_metrics.ipynb)
     starts with an editable prediction and counts four possible outcomes.
   - [04 · Logistic regression](notebooks/04_logistic_regression.ipynb)
     follows a score from a weighted sum to an alert, then fits and evaluates
     the model. Change the invented amount in section 4 to check the math.
   - [05 · Amount-weighted recall](notebooks/05_amount_weighted_recall.ipynb)
     investigates missed fraud. Change the three example decisions in
     section 1 or the number of largest misses in section 5.1.
   - [06 · Weighting and Random Forest](notebooks/06_weighting_and_random_forest.ipynb)
     explains training weights, tree splits and averaging. After fitting
     the models, try changing `practice_budget` in section 4.2.
   - [07 · Review costs](notebooks/07_review_costs.ipynb) works through
     break-even prices at 50 reviews. Section 4 starts at 83 reviews.
     Change the capacity, prevention fraction or either cost and rerun
     that section without retraining.
   - [08 · Review budget](notebooks/08_review_budget.ipynb) compares all
     eligible queue sizes. Try an extra false-alert cost of 60 in section 5.
   - [09 · Probability calibration](notebooks/09_probability_calibration.ipynb)
     explores the difference between a ranking and a probability. Try
     `practice_score = 0.90` in section 2.2.
   - [10 · Duplicate sensitivity](notebooks/10_duplicate_sensitivity.ipynb)
     changes how repeats contribute to training. Compare 60 and 72
     reviews in section 5.
   - [11 · Amount features](notebooks/11_amount_features.ipynb) compares
     five representations. Try 74 and 81 reviews in section 5.
   - [12 · Explaining a score](notebooks/12_explaining_a_score.ipynb)
     reconstructs the score for an invented payment. Edit `practice_v17`
     or `practice_amount` in section 5.
   - [13 · Time stability](notebooks/13_time_stability.ipynb) checks
     three consecutive windows. Change `practice_block` in section 2.2
     or `practice_reviews` in section 5.
   - [14 · Final policy](notebooks/14_final_policy.ipynb) compares eight
     candidates, checks tied scores and saves the fitted policy locally.
     Try three scores in section 4.1 or change `practice_extra_cost`
     in section 7 to explore another scenario.
2. Choose **Select Kernel → Python Environments** and select the project's
   `.venv`. The install command above includes the notebook dependencies.
3. Press **Shift + Enter** to work through each cell or **Run All** to
   reproduce the results. Notebook 01 and notebooks 04 through 14 refresh
   charts under `reports/figures/`. The notebooks leave the raw CSV unchanged.

Notebook 14 checks the time column first and loads complete records only
before hour 36. Section 6 writes `models/review-policy-v1.joblib` with
the training-only pipeline, cutoff, target, cost assumptions and package
versions. It checks the reloaded decisions against the whole validation
shift and replays the boundary examples individually. This file stays
out of Git. Recreate it locally using the pinned environment and load
only trusted artifacts you built yourself.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/fraud_detection/` | Reusable Python code shared by experiments and the eventual app |
| `tests/` | Automated checks run by pytest |
| `notebooks/` | Exploratory analysis and experiments |
| `data/raw/`, `data/processed/` | Original inputs and derived datasets, kept locally |
| `models/` | Trained pipelines, kept locally |
| `reports/figures/` | Selected plots for sharing results |
| `app/` | Future transaction simulator and dashboard |

## Evaluation plan

- **Respect time order.** Train on earlier transactions and reserve later
  transactions for validation and testing. Keep equal timestamps together.
  Two days of data limit what we can conclude about future performance.
- **Protect the test set.** Use the saved version 1 policy once on the
  remaining transactions from hour 36 onward. Record alerts before checking
  labels. Keep the training fit, cutoff, workload target and costs fixed.
  Report every alert, including any over target, and compare estimated
  savings with no reviews.
- **Measure both kinds of mistakes.** Report missed fraud and false alerts
  alongside precision, recall, F1, PR-AUC, and ROC-AUC. A high accuracy score
  alone can hide missed fraud when legitimate transactions dominate.

## Development workflow

Use a short branch for each change. Run the checks above, review
`git diff --staged`, and commit related work together. Keep real customer
information, credentials, and private notebook outputs out of the repository.
The planned simulator is an educational demonstration only.
