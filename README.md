# Credit Card Fraud Detection

How many fraudulent transactions can a model flag, and how many legitimate
payments would someone have to review to catch them?

This project uses the public, anonymized ULB credit card fraud dataset to
study that trade-off. The planned demo will replay transactions, score them
before revealing their labels, and show how the alert threshold affects results.

**Current status — Phase 2, preprocessing and feature engineering.** The
[exploration notebook](notebooks/01_data_exploration.ipynb) audits the data
and examines first-day patterns. The [preprocessing notebook](notebooks/02_preprocessing_and_features.ipynb)
builds two ways to represent each payment and checks that they work in
single-payment replay. No classifier has been trained.

## Preparing payments for modeling

The [preprocessing code](src/fraud_detection/features.py) splits payments by
elapsed time before learning any scaling settings. Matching timestamps stay
together. We keep all zero amounts, large payments and repeated records.

| Window | Elapsed time | Records | Purpose |
| --- | --- | ---: | --- |
| Training | Before hour 24 | 144,786 | Learn preprocessing settings and later fit models |
| Validation | From hour 24 to just before 36 | 47,445 | Compare candidate models and alert thresholds later |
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

The notebook checks the math against scikit-learn and reproduces the same
features for an invented payment alone and in a batch. Validation inputs
pass through the fitted transformer for a compatibility check. We have
yet to evaluate whether either representation improves detection.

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
fraud recall**. This calculation describes the dataset's class imbalance.
No model has been trained.

### Would removing repeated rows affect both classes equally?

![Extra copies account for 0.37% of legitimate rows and 3.86% of fraud rows](reports/figures/repeat-rates.png)

Across the full file, 773 groups contain 1,854 records that match on all 31
fields, including the label. Keeping one row per group would exclude 1,062
legitimate records and 19 of the 492 fraud records. Those 19 extra fraud
records come from 11 pairs, one group of four and one group of six.
Without transaction IDs, we cannot tell whether identical rows represent
separate payments. **All rows remain in the analysis.** A later experiment
will compare both training policies on the same validation period.

### What can small payments tell us?

After the file-wide audit, exploration is limited to the first 24 elapsed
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

1. Open [01 · Exploration](notebooks/01_data_exploration.ipynb) or
   [02 · Preprocessing and features](notebooks/02_preprocessing_and_features.ipynb)
   in VS Code with the Python and Jupyter extensions installed. Each notebook
   runs independently with the same local CSV.
2. Choose **Select Kernel → Python Environments** and select the project's
   `.venv`. The install command above includes the notebook dependencies.
3. Press **Shift + Enter** to work through each cell or **Run All** to
   reproduce the results. Notebook 01 refreshes the charts under
   `reports/figures/`. Notebook 02 keeps transformations in memory. Try
   changing `practice_amount` in section 6.1 to see each arithmetic step.
   Neither notebook changes the raw CSV.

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
- **Protect the test set.** Fit preprocessing on training data only. Select
  the model and threshold using validation data before final testing.
- **Measure both kinds of mistakes.** Report missed fraud and false alerts
  alongside precision, recall, F1, PR-AUC, and ROC-AUC. A high accuracy score
  alone can hide missed fraud when legitimate transactions dominate.

## Development workflow

Use a short branch for each change. Run the checks above, review
`git diff --staged`, and commit related work together. Keep real customer
information, credentials, and private notebook outputs out of the repository.
The planned simulator is an educational demonstration only.
