# Day 07 - Machine Learning Build Recap

This recap brings together the six learning projects currently present in the
repository: the five numbered daily exercises (Days 01-05) and the weekly
MLKit project. Together, they move from regularized regression and basic
classification through model evaluation and small, from-scratch ML
implementations.

## Projects

### Day 01 - Ridge and Lasso Regression

Fits Ridge and Lasso models to a small two-feature dataset at several
regularization strengths, compares how the coefficients change, and saves a
coefficient-path plot. The exercise highlights the difference between
L2-regularization and L1-regularization, including Lasso's ability to reduce
coefficients to zero.

Project: [`Day-01-Ridge-Lasso-From-Scratch`](../Day-01-Ridge-Lasso-From-Scratch/)

### Day 02 - Fruit Classifier

Demonstrates K-nearest neighbors on a small apple-and-orange dataset. It
calculates distances for a sample, selects the nearest neighbors, predicts the
majority class, and visualizes the sample alongside the two fruit groups.

Project: [`Day-02-Fruit-Classifier`](../Day-02-Fruit-Classifier/)

### Day 03 - Decision Tree Classifier

Trains a scikit-learn decision tree on a small weather-and-humidity dataset,
prints predictions and accuracy, and saves a visualization of the trained
tree. This exercise introduces interpretable, rule-based classification.

Project: [`Day-03-Decision-Tree-Classifier`](../Day-03-Decision-Tree-Classifier/)

### Day 04 - Gradient Boosting Regressor

Uses scikit-learn's `GradientBoostingRegressor` with a small illustrative
house-area dataset. It reports predictions and regression metrics, then
estimates a price for a 1,000-square-foot example. The data is synthetic and
the output is for learning only, not real-world valuation.

Project: [`Day-04-Gradient-Booster`](../Day-04-Gradient-Booster/)

### Day 05 - Mini ML Evaluation

Covers a lightweight binary-classification evaluation workflow, including a
train/test split, standardization, threshold-based predictions, confusion
matrix counts, ROC and precision-recall curves, five-fold index splitting, and
basic error analysis. The script prints results and saves evaluation plots.

Project: [`Day-05-Mini-Ml-Evaluation`](../Day-05-Mini-Ml-Evaluation/)

### Weekly Project - MLKit

Builds a small NumPy-based machine-learning toolkit with linear and logistic
regression, Ridge and Lasso regularization, a decision tree classifier, and
classification metrics. It includes tests, a runnable sample, and benchmarks
that compare selected implementations with scikit-learn. The project is
educational and is not intended to replace production ML libraries.

Project: [`weekly-project-mlkit`](../weekly-project-mlkit/)

## Learning progression

Across these builds, the work progresses from understanding regularization
and distance-based classification to tree models, boosting, and evaluation.
The MLKit project then brings several of those ideas together by implementing
algorithms and metrics directly and comparing them with an established
library.

Each project has its own README and `requirements.txt`. Refer to the relevant
project directory for setup instructions, runnable commands, outputs, and
project-specific limitations.
