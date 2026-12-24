# Day 11 - Stable Softmax and Cross-Entropy

A small, beginner-friendly NumPy example that turns model scores into class probabilities, measures the prediction error, and calculates the gradient used to improve a classifier.

## What this project demonstrates

- **Softmax:** converts a list of scores (logits) into probabilities that add up to 1.
- **Numerical stability:** subtracts the largest score before exponentiation to help avoid overflow.
- **Cross-entropy loss:** gives a higher loss when the correct class has a lower predicted probability.
- **Gradient:** calculates the softmax-cross-entropy gradient for the selected target class.

The example uses three scores and treats index `0` as the correct class. It prints the probabilities, gradient, and loss.

## Requirements

- Python 3.8 or newer
- NumPy

## Setup

From this directory, install NumPy with:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Project structure

```text
.
|-- main.py
|-- README.md
`-- requirements.txt
```

This is a compact learning example, not a complete classifier or training framework.
