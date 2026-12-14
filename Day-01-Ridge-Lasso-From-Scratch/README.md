# Ridge and Lasso Regression

A compact, runnable demonstration of how Ridge and Lasso regularization affect
linear-model coefficients. The script fits both models to a small two-feature
dataset, then saves a comparison plot of their coefficient paths.

## What this project does

- Fits scikit-learn `Ridge` and `Lasso` models at alpha values `0`, `1`, `8`,
  `10`, and `100`.
- Compares the fitted coefficients for each of the two input features.
- Saves a publication-quality plot to
  `result/ridge_lasso_coefficient_paths.png`.

Ridge regularization penalizes the sum of squared coefficients, while Lasso
penalizes the sum of their absolute values. Increasing alpha strengthens the
penalty; Lasso can drive coefficients to zero.

## Requirements

- Python 3.14.5 (the version used to verify this project)
- Dependencies listed in [`requirements.txt`](requirements.txt)

## Setup

From this directory, create and activate a virtual environment, then install
the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script writes the plot into the `result` directory, creating that directory
if it does not already exist. The generated PNG is saved at 300 DPI.

## Project structure

```text
.
├── main.py
├── requirements.txt
├── README.md
└── result/
    └── ridge_lasso_coefficient_paths.png
```

## Note on alpha zero

The alpha-zero Ridge fit represents an unregularized baseline. Scikit-learn may
emit a convergence recommendation for this setting; use `LinearRegression`
when an unregularized estimator is required in a production workflow.
