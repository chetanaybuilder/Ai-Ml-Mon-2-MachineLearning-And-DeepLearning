"""Compare all MLKit model families with scikit-learn and chart timings."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score as sklearn_f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from mlkit.decision_tree import predict_tree, train_tree
from mlkit.knn import prediction as knn_prediction, train_Knn
from mlkit.linear_model import (
    predict,
    predict_logistic,
    train,
    train_logistic,
)
from mlkit.metrics import accuracy, f1_score, precision, recall
from mlkit.regularization import (
    predict_lasso,
    predict_ridge,
    train_lasso,
    train_ridge,
)


SAMPLE_SIZES = (80, 160, 320)
REGRESSION_FAMILIES = ("Linear", "Ridge", "Lasso")
CLASSIFICATION_FAMILIES = ("Logistic", "KNN", "Tree")
IMPLEMENTATIONS = tuple(
    f"{implementation} {family}"
    for family in REGRESSION_FAMILIES + CLASSIFICATION_FAMILIES
    for implementation in ("MLKit", "sklearn")
)


def _measure(callable_, repeats=3):
    """Return median elapsed seconds and the last call's predictions."""
    durations = []
    predictions = None
    for _ in range(repeats):
        started = perf_counter()
        predictions = callable_()
        durations.append(perf_counter() - started)
    return median(durations), predictions


def _classification_scores(y_true, y_pred):
    """Score predictions with MLKit and check them against sklearn."""
    scores = {
        "accuracy": float(accuracy(y_true, y_pred)),
        "precision": float(precision(y_true, y_pred)),
        "recall": float(recall(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }
    reference = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": sklearn_f1_score(y_true, y_pred, zero_division=0),
    }
    if not np.allclose(list(scores.values()), list(reference.values())):
        raise AssertionError("MLKit classification metrics differ from scikit-learn.")
    return scores


def _record(results, name, callable_, score_function):
    seconds, predictions = _measure(callable_)
    results[name]["seconds"].append(seconds)
    results[name]["scores"].append(score_function(predictions))


def run_benchmarks():
    """Benchmark regression, classification, and classification metrics."""
    rng = np.random.default_rng(42)
    results = {name: {"seconds": [], "scores": []} for name in IMPLEMENTATIONS}

    for sample_size in SAMPLE_SIZES:
        split = int(sample_size * 0.75)
        X = rng.uniform(-1.0, 1.0, sample_size)
        y = 2.5 * X - 0.75 + rng.normal(0.0, 0.1, sample_size)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        def mlkit_linear():
            weights, bias = train(
                X_train, y_train, learning_rate=0.05, iterations=1000
            )
            return predict(X_test, weights, bias)

        sklearn_linear = LinearRegression()

        def sklearn_linear_run():
            sklearn_linear.fit(X_train.reshape(-1, 1), y_train)
            return sklearn_linear.predict(X_test.reshape(-1, 1))

        def regression_mse(predictions):
            return {"MSE": float(np.mean((predictions - y_test) ** 2))}

        _record(results, "MLKit Linear", mlkit_linear, regression_mse)
        _record(results, "sklearn Linear", sklearn_linear_run, regression_mse)

        alpha = 0.01

        def mlkit_ridge():
            weights = train_ridge(
                X_train, y_train, learning_rate=0.05, iterations=1000, alpha=alpha
            )
            return predict_ridge(X_test, *weights)

        sklearn_ridge = Ridge(alpha=2 * alpha * len(X_train))

        def sklearn_ridge_run():
            sklearn_ridge.fit(X_train.reshape(-1, 1), y_train)
            return sklearn_ridge.predict(X_test.reshape(-1, 1))

        def mlkit_lasso():
            weights = train_lasso(
                X_train, y_train, learning_rate=0.05, iterations=1000, alpha=alpha
            )
            return predict_lasso(X_test, *weights)

        sklearn_lasso = Lasso(alpha=alpha, max_iter=10000)

        def sklearn_lasso_run():
            sklearn_lasso.fit(X_train.reshape(-1, 1), y_train)
            return sklearn_lasso.predict(X_test.reshape(-1, 1))

        _record(results, "MLKit Ridge", mlkit_ridge, regression_mse)
        _record(results, "sklearn Ridge", sklearn_ridge_run, regression_mse)
        _record(results, "MLKit Lasso", mlkit_lasso, regression_mse)
        _record(results, "sklearn Lasso", sklearn_lasso_run, regression_mse)

        X_classification = rng.normal(size=(sample_size, 2))
        y_classification = (X_classification[:, 0] > 0).astype(int)
        X_class_train, X_class_test = (
            X_classification[:split],
            X_classification[split:],
        )
        y_class_train, y_class_test = (
            y_classification[:split],
            y_classification[split:],
        )
        X_logistic_train = X_class_train[:, 0]
        X_logistic_test = X_class_test[:, 0]

        def classification_metrics(predictions):
            return _classification_scores(y_class_test, predictions)

        def mlkit_logistic():
            weights = train_logistic(
                X_logistic_train,
                y_class_train,
                learning_rate=0.1,
                iterations=1000,
            )
            return predict_logistic(X_logistic_test, *weights)

        sklearn_logistic = LogisticRegression(C=1e6, random_state=42)

        def sklearn_logistic_run():
            sklearn_logistic.fit(X_logistic_train.reshape(-1, 1), y_class_train)
            return sklearn_logistic.predict(X_logistic_test.reshape(-1, 1))

        _record(results, "MLKit Logistic", mlkit_logistic, classification_metrics)
        _record(results, "sklearn Logistic", sklearn_logistic_run, classification_metrics)

        def mlkit_knn():
            train_X, train_y = train_Knn(X_class_train, y_class_train)
            return np.array(
                [
                    knn_prediction(train_X, train_y, sample, k=5)
                    for sample in X_class_test
                ]
            )

        sklearn_knn = KNeighborsClassifier(n_neighbors=5)

        def sklearn_knn_run():
            sklearn_knn.fit(X_class_train, y_class_train)
            return sklearn_knn.predict(X_class_test)

        _record(results, "MLKit KNN", mlkit_knn, classification_metrics)
        _record(results, "sklearn KNN", sklearn_knn_run, classification_metrics)

        def mlkit_tree():
            tree = train_tree(
                X_class_train, y_class_train, max_depth=5, min_samples=2
            )
            return predict_tree(X_class_test, tree)

        sklearn_tree = DecisionTreeClassifier(max_depth=5, random_state=42)

        def sklearn_tree_run():
            sklearn_tree.fit(X_class_train, y_class_train)
            return sklearn_tree.predict(X_class_test)

        _record(results, "MLKit Tree", mlkit_tree, classification_metrics)
        _record(results, "sklearn Tree", sklearn_tree_run, classification_metrics)

    return results


def _plot_families(axes, results, families, colors):
    for family_index, (family, color) in enumerate(zip(families, colors)):
        for implementation, marker, offset, linestyle in (
            ("MLKit", "o", -0.12, "-"),
            ("sklearn", "^", 0.12, "--"),
        ):
            name = f"{implementation} {family}"
            axes.plot(
                SAMPLE_SIZES,
                [family_index + offset] * len(SAMPLE_SIZES),
                np.asarray(results[name]["seconds"]) * 1000,
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=2,
                label=name,
            )

    axes.set_xlabel("Dataset size (samples)", labelpad=10)
    axes.set_ylabel("Algorithm family", labelpad=10)
    axes.set_yticks(range(len(families)))
    axes.set_yticklabels(families)
    axes.set_zlabel("Median fit + predict (ms)", labelpad=8)
    axes.view_init(elev=25, azim=-58)
    axes.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=8)


def save_3d_chart(results, output_path):
    """Save 3D runtime views for regression and classification."""
    figure = plt.figure(figsize=(15, 7))
    regression_axes = figure.add_subplot(121, projection="3d")
    classification_axes = figure.add_subplot(122, projection="3d")
    _plot_families(
        regression_axes,
        results,
        REGRESSION_FAMILIES,
        ("#2563eb", "#059669", "#dc2626"),
    )
    _plot_families(
        classification_axes,
        results,
        CLASSIFICATION_FAMILIES,
        ("#7c3aed", "#0891b2", "#ea580c"),
    )
    regression_axes.set_title("Regression: linear, Ridge, and Lasso")
    classification_axes.set_title("Classification: logistic, KNN, and tree")
    figure.suptitle("MLKit vs. scikit-learn | 3D benchmark", fontsize=16)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.83, wspace=0.06)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def print_results(results):
    """Print runtime and model-quality scores for every comparison."""
    print("Regression score: test MSE (lower is better).")
    print("Classification scores: accuracy / precision / recall / F1.")
    print(f"{'N':>5}  {'Implementation':<18} {'Median ms':>12}  Scores")
    print("-" * 94)
    for index, sample_size in enumerate(SAMPLE_SIZES):
        for name in IMPLEMENTATIONS:
            seconds = results[name]["seconds"][index]
            scores = results[name]["scores"][index]
            score_text = (
                f"MSE={scores['MSE']:.5f}"
                if "MSE" in scores
                else (
                    f"A={scores['accuracy']:.3f} "
                    f"P={scores['precision']:.3f} "
                    f"R={scores['recall']:.3f} "
                    f"F1={scores['f1']:.3f}"
                )
            )
            print(f"{sample_size:>5}  {name:<18} {seconds * 1000:>12.3f}  {score_text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).with_name("benchmark_3d.png")
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"output chart path (default: {default_output})",
    )
    arguments = parser.parse_args()

    results = run_benchmarks()
    print_results(results)
    save_3d_chart(results, arguments.output)
    print(f"\n3D chart saved to: {arguments.output.resolve()}")


if __name__ == "__main__":
    main()
