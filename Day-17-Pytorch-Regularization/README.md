# PyTorch Regularization

A compact example of training a fully connected PyTorch model with several
regularization techniques. The script uses synthetic data so it can be run
without downloading a dataset.

## Techniques demonstrated

- **Dropout:** applies a dropout rate of `0.3` in the hidden layer.
- **Weight decay:** uses AdamW with a weight decay of `0.05`.
- **Input noise:** adds Gaussian noise during training.
- **Early stopping:** monitors validation mean squared error and stops after
  15 consecutive epochs without improvement, with a maximum of 200 epochs.

The random seed is fixed to make the generated data and training run
reproducible for a given PyTorch version and environment.

## Requirements

- Python
- PyTorch (listed in `requirements.txt`)

## Setup

From this directory, install the dependency:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script prints the final epoch's training loss and validation loss, along
with the best validation loss observed.
