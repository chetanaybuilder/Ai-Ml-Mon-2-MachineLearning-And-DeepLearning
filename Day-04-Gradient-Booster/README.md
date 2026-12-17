# Gradient Boosting Regressor

A compact machine-learning example that uses scikit-learn's
`GradientBoostingRegressor` to estimate a sample house price from its area.
The script trains on a small, illustrative dataset, prints predictions and
regression metrics, and estimates a value for a 1,000-square-foot house.

> **Note:** The dataset is synthetic and intentionally small. This example is
> for learning purposes only; its predictions are not suitable for real estate
> valuation or financial decisions.

## Requirements

- Python 3.9 or newer
- Packages listed in [`requirements.txt`](requirements.txt)

## Setup

From this directory, create and activate a virtual environment, then install
the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

The script prints the actual and predicted sample prices, mean squared error,
R² score, and the model's prediction for a 1,000-square-foot house.

## Project files

- `main.py` — sample dataset, model training, evaluation, and prediction.
- `requirements.txt` — Python package dependencies.
