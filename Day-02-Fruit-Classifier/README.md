# Fruit Classifier

A small, self-contained fruit classification example using the k-nearest
neighbors (KNN) method. The script classifies a sample from a six-point
apple-and-orange dataset and saves a plot of the result.

## How it works

The script calculates the Euclidean distance from the new sample `[2, 2]` to
each dataset point, selects the three nearest points, and predicts the most
common fruit label among them. The chart shows both fruit groups and the new
sample.

## Requirements

- Python 3.9 or newer
- Dependencies listed in [`requirements.txt`](requirements.txt)

## Setup

From this directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The predicted label is printed in the terminal. The chart is saved to
`result/fruit_classification.png`; the `result` directory is created
automatically if it does not exist.

## Project structure

```text
.
├── main.py
├── requirements.txt
├── README.md
└── result/
    └── fruit_classification.png
```

This example is intended for learning and is not a production classifier.
