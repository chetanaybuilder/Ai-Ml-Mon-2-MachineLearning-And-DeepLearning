# Decision Tree Classifier

A small Python example that trains a scikit-learn decision tree on a sample
weather-and-humidity dataset, reports its predictions and accuracy, and saves a
visualization of the trained tree.

## Requirements

- Python 3.9 or newer
- Packages listed in [`requirements.txt`](requirements.txt)

## Setup

From the project directory, create and activate a virtual environment, then
install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

The script prints the test predictions, actual labels, and accuracy to the
terminal. It creates the `results` directory if needed and saves the decision
tree plot to `results/decision_tree.png`. The plot is saved directly, so the
script can also run in environments without a graphical display.

## Project files

- `main.py` — dataset, model training, evaluation, and plot generation.
- `requirements.txt` — Python package dependencies.
- `results/` — generated output, including the decision tree visualization.
