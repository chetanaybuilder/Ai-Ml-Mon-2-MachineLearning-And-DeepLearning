# Mini ML Evaluation

A compact, dependency-light Python example covering basic binary-classification
evaluation. The script uses a small synthetic dataset to demonstrate a
train/test split, training-set standardization, threshold-based predictions,
confusion-matrix counts, ROC and precision-recall curves, five-fold index
splitting, and simple error analysis.

## Requirements

- Python 3.8 or newer
- NumPy
- Matplotlib

## Setup

Create and activate a virtual environment if desired, then install the
dependencies:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the requirements:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script prints evaluation details to the console and saves publication-size
ROC and precision-recall charts in the `result/` directory. The directory is
created automatically when the script runs.

## Project layout

```text
.
├── main.py
├── README.md
├── requirements.txt
└── result/                 # Generated charts (created at runtime)
```

## Notes

This is an instructional example, not a production evaluation pipeline. Its
dataset is intentionally tiny and synthetic, and its prediction scores are
derived directly from the feature values. Use a representative dataset,
appropriate validation strategy, and a trained model for real-world work.
