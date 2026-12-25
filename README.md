# Credit Card Fraud Detection

How many fraudulent transactions can a model flag, and how many legitimate
payments would someone have to review to catch them?

This project will explore that trade-off using public or synthetic transaction
data. The planned demo will let users simulate transactions and see how changing
the alert threshold affects the results.

**Current status — Phase 1.** The Python development environment, package
structure, and automated setup check are ready. Dataset selection, model
training, and the dashboard are still ahead. No performance results are
available yet.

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

- **Choose data with the demo in mind.** Document the source, license, and
  limitations. Use only features available when a transaction is scored.
- **Protect the test set.** Split before fitting preprocessing steps. Choose
  the model and alert threshold using training and validation data.
- **Measure both kinds of mistakes.** Report missed fraud and false alerts
  alongside precision, recall, F1, PR-AUC, and ROC-AUC. A high accuracy score
  alone can hide missed fraud when legitimate transactions dominate.

## Development workflow

Use a short branch for each change. Run the checks above, review
`git diff --staged`, and commit related work together. Keep real customer
information, credentials, and private notebook outputs out of the repository.
The planned simulator is an educational demonstration only.
