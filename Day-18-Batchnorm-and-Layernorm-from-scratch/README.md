# Batch Normalization and Layer Normalization from Scratch

This project demonstrates batch normalization and layer normalization using
NumPy. Both operations are implemented directly in `main.py` without a deep
learning framework.

## What it demonstrates

- **Batch normalization:** normalizes each feature across the batch (axis 0).
- **Layer normalization:** normalizes each sample across its features (axis 1).
- Uses learnable scale (`gamma`) and shift (`beta`) parameters, initialized to
  ones and zeros respectively.
- Adds a small epsilon to each variance before taking the square root to
  improve numerical stability.
- Prints the normalized values and their means and variances for verification.

## Requirements

- Python 3.9 or later
- NumPy

## Setup

From this directory, install the dependency:

```bash
python -m pip install -r req.txt
```

## Run

```bash
python main.py
```

The output includes the batch-normalized and layer-normalized arrays, followed
by their means and variances. The normalized means should be close to zero and
the variances close to one, subject to the configured epsilon and floating
point precision.
