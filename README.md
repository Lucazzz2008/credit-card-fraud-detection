# Credit Card Fraud Detection

How many fraudulent transactions can a model flag, and how many legitimate
payments would someone have to review to catch them?

This project uses the public, anonymized ULB credit card fraud dataset to
study that trade-off. The planned demo will replay transactions, score them
before revealing their labels, and show how the alert threshold affects results.

**Current status — Phase 2, data intake.** The dataset has been selected and
checked. Exploratory analysis, model training, and the dashboard are still ahead.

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

The raw data retains repeated rows. Without transaction IDs we cannot tell
whether identical records represent separate payments. We will check how
retaining or removing repeats affects the results.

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
