# Linear Regression (from-scratch)

From-scratch implementation of the Linear Regression algorithm based on the author's notes from Stanford CS229 (Andrew Ng). This repository is an educational implementation written in plain Python that demonstrates the core ideas behind linear regression, including model representation, loss calculation, and batch gradient descent training.

## Contents

- `linear_regression.py` — Library that provides:
  - `LinearRegression(size)` — simple linear model storing `size` parameters (initialized to zeros).
  - `predict(input_feature_vector)` — returns the scalar prediction for a feature vector.
  - `compute_loss(dataset)` — computes the sum-of-squared-errors loss (divided by 2) over a formatted dataset.
  - `update(learning_rate, training_set)` — performs one batch gradient-descent update over the training set.
  - `dataset_formatter(raw_data)` — helper to convert raw CSV-like strings into the dataset structure used by the model.
  - `map_job(job)` — maps job strings to integer indices used in feature vectors.

- `train.py` — example training script that shows how to format a small dataset, create a model, and run repeated updates. Run it with `python train.py` to reproduce the example training loop.

## How the code represents data

Each example in a formatted dataset is a dictionary with keys:
- `feature_vector`: a list of numbers. In this repository the format is `[1, age, job_index]` where `1` is the intercept term, `age` is an integer, and `job_index` is an integer produced by `map_job(job)`.
- `label`: the target value (salary) as an integer.

`dataset_formatter` expects raw lines like: `"24,Software Engineer,7300"` and produces the described structure.

## Quick start — run the training example

1. Clone the repo and change directory:

```bash
git clone https://github.com/Ronit-Serva/Linear-Regression.git
cd Linear-Regression
```

2. Run the example training script:

```bash
python train.py
```

This script builds a small dataset, creates `LinearRegression(3)` (three parameters for `[1, age, job]`), prints the initial loss, runs a number of updates and prints loss after each update, then prints the learned parameters and an example prediction.

## Use the library from Python

You can import and use the code directly. Example using the same API as `train.py`:

```python
import linear_regression

raw_labelled_data = [
    "24,Software Engineer,7300",
    "26,High School Teacher,6100",
    "27,Dentist,12700",
    # ...
]

dataset = linear_regression.dataset_formatter(raw_labelled_data)
model = linear_regression.LinearRegression(3)  # 3 parameters: intercept, age, job

# training hyperparameters
learning_rate = 0.00013
total_updates = 10000

for _ in range(total_updates):
    model.update(learning_rate, dataset)

print("Trained parameters:", model.parameters)
print("Example prediction:", model.predict([1, 43, 2]))
```

Adjust `learning_rate` and `total_updates` in `train.py` or your script to change training behaviour.

## Notes and limitations

- This implementation is intentionally simple and uses plain Python lists. It is intended for learning and small examples only — it is not optimized for performance or numerical stability.
- There are no external dependencies (no NumPy required).
- The loss calculation and update code follow the textbook idea of batch gradient descent but do not normalize or scale features automatically.

## Contributing

Improvements are welcome — for example: adding vectorized NumPy implementations, unit tests, example notebooks, or a command-line argument parser for `train.py`.

## License

Add a license file if you want to set an explicit license (e.g., MIT).