"""Train and verify a NumPy logistic regression model on WDBC."""

import argparse
from pathlib import Path

import numpy as np


def sigmoid(z):
    """Compute the sigmoid without exponentiating large positive values."""
    z = np.asarray(z, dtype=np.float64)
    result = np.empty_like(z)
    nonnegative = z >= 0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-z[nonnegative]))
    exp_z = np.exp(z[~nonnegative])
    result[~nonnegative] = exp_z / (1.0 + exp_z)
    return result


def _training_inputs(X, y, w, b):
    X, y, w = np.asarray(X), np.asarray(y), np.asarray(w, dtype=np.float64)
    b = np.asarray(b)
    if X.ndim != 2 or y.ndim != 1 or w.ndim != 1:
        raise ValueError("Expected X with shape (m, n), y with (m,), and w with (n,).")
    if X.shape != (y.size, w.size) or y.size == 0:
        raise ValueError("Sample and feature counts must match, with at least one sample.")
    if b.ndim != 0:
        raise ValueError("The intercept b must be a scalar.")
    return X, y, w, float(b)


def compute_loss(X, y, w, b, lam):
    """Return mean binary cross-entropy plus L2 regularization."""
    X, y, w, b = _training_inputs(X, y, w, b)
    scores = X @ w + b
    # For y=1 this is log(1 + exp(-z)), and for y=0 it is log(1 + exp(z)).
    cross_entropy = np.logaddexp(0.0, (1.0 - 2.0 * y) * scores).mean()
    return float(cross_entropy + lam * (w @ w) / (2 * len(y)))


def compute_gradients(X, y, w, b, lam):
    """Return analytic gradients for the weights and the intercept."""
    X, y, w, b = _training_inputs(X, y, w, b)
    residual = sigmoid(X @ w + b) - y
    dw = (X.T @ residual + lam * w) / len(y)
    db = float(residual.mean())
    return dw, db


def gradient_descent(X, y, w_init, b_init, lr, lam, num_iters):
    """Run full-batch gradient descent. History starts at iteration zero."""
    w = np.array(w_init, dtype=np.float64, copy=True)
    b = float(b_init)
    history = [compute_loss(X, y, w, b, lam)]
    for _ in range(num_iters):
        if not np.isfinite(history[-1]):
            break
        dw, db = compute_gradients(X, y, w, b, lam)
        w -= lr * dw
        b -= lr * db
        history.append(compute_loss(X, y, w, b, lam))
    return w, b, np.asarray(history)


def predict_proba(X, w, b):
    """Return P(y=1), the predicted probability of the benign class."""
    return sigmoid(X @ w + b)


def predict(X, w, b, threshold=0.5):
    """Predict label 1 when the benign probability reaches the threshold."""
    return (predict_proba(X, w, b) >= threshold).astype(int)


def numerical_gradient(f, x, eps=1e-5):
    """Estimate derivatives by central differences on a copy of x."""
    point = np.array(x, dtype=np.float64, copy=True)
    gradient = np.empty_like(point)
    for index in np.ndindex(point.shape):
        value = point[index]
        point[index] = value + eps
        high = f(point)
        point[index] = value - eps
        low = f(point)
        point[index] = value
        gradient[index] = (high - low) / (2 * eps)
    return gradient


def check_gradients(X, y):
    """Check a hand-computed case and the regularized gradient on real data."""
    small_X = np.array([[1.0, 0.0], [0.0, 2.0]])
    small_y, zero = np.array([1, 0]), np.zeros(2)
    np.testing.assert_allclose(compute_loss(small_X, small_y, zero, 0.0, 0.1), np.log(2))
    dw, db = compute_gradients(small_X, small_y, zero, 0.0, 0.1)
    np.testing.assert_allclose(np.r_[dw, db], [-0.25, 0.5, 0.0])

    X, y = X[:16], y[:16]
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.01, X.shape[1])
    b = float(rng.normal(0.0, 0.01))
    lam, eps, tolerance = 0.1, 1e-5, 1e-7
    dw, db = compute_gradients(X, y, w, b, lam)
    numeric_dw = numerical_gradient(lambda weights: compute_loss(X, y, weights, b, lam), w, eps)
    numeric_db = numerical_gradient(lambda bias: compute_loss(X, y, w, bias, lam), b, eps)
    analytic = np.r_[dw, db]
    numeric = np.r_[numeric_dw, numeric_db]
    relative_error = np.linalg.norm(analytic - numeric) / (
        np.linalg.norm(analytic) + np.linalg.norm(numeric)
    )
    transcript = (
        "Hand-calculated case: PASS\n"
        f"Central difference on {len(y)} samples | lambda={lam} | eps={eps:.0e}\n"
        f"Max absolute weight error : {np.max(np.abs(dw - numeric_dw)):.3e}\n"
        f"Absolute intercept error  : {abs(db - numeric_db):.3e}\n"
        f"Combined relative error    : {relative_error:.3e}\n"
        f"Required relative error    : < {tolerance:.0e}\n"
        f"{'PASS' if relative_error < tolerance else 'FAIL'}"
    )
    print(transcript, flush=True)
    if not relative_error < tolerance:
        raise RuntimeError("Gradient check failed. Training was stopped.")
    return transcript


def report_numerical_stability():
    """Compare the direct formulas with the stable formulas on extreme inputs."""
    scores, y = np.array([-1000.0, 1000.0]), np.array([1, 0])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        naive_prob = 1.0 / (1.0 + np.exp(-scores))
        naive_loss = -(y * np.log(naive_prob) + (1 - y) * np.log(1 - naive_prob))
    stable_loss = np.logaddexp(0.0, (1 - 2 * y) * scores)
    print(f"Stability z={scores}: naive loss={naive_loss}; stable loss={stable_loss}")
    np.testing.assert_allclose(sigmoid(scores), [0, 1])
    np.testing.assert_allclose(stable_loss, [1000, 1000])


def report_loss(label, loss_history):
    """Report a common loss target and recent increases for each training run."""
    target_steps = np.flatnonzero(loss_history <= 0.10)
    first_target = str(target_steps[0]) if target_steps.size else "not reached"
    finite = np.isfinite(loss_history).all()
    increases = np.count_nonzero(np.diff(loss_history[-101:]) > 1e-8) if finite else "-"
    print(
        f"{label:>15}  final J={loss_history[-1]:11.6f}  J<=0.10 at={first_target:>11}"
        f"  rises(last 100)={increases!s:>3}  nonfinite={not finite}"
    )


def report_metrics(name, train_y, train_pred, test_y, test_pred, malignant_scores):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    metrics = (
        accuracy_score(train_y, train_pred),
        accuracy_score(test_y, test_pred),
        precision_score(test_y, test_pred, pos_label=0, zero_division=0),
        recall_score(test_y, test_pred, pos_label=0, zero_division=0),
        f1_score(test_y, test_pred, pos_label=0, zero_division=0),
        roc_auc_score(1 - test_y, malignant_scores),
    )
    print(f"{name:>9} " + " ".join(f"{value:>11.6f}" for value in metrics))


def plot_results(output_dir, transcript, learning_curves, regularization, scaling_curves):
    from matplotlib import pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    for curves, name, title, loss_scale in (
        (learning_curves, "learning_rates.png", "Learning rate and training loss", "linear"),
        (scaling_curves, "standardization.png", "Standardized and raw features", "log"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
        for label, history in curves.items():
            ax.plot(history, label=label, linewidth=1.7)
        ax.axhline(0.10, color="#59616b", linestyle=":", label="Loss target (0.10)")
        ax.set_xscale("symlog", linthresh=1)
        ax.set(xlabel="Gradient descent step", ylabel="Training objective J",
               xlim=(0, max(len(history) - 1 for history in curves.values())),
               yscale=loss_scale, title=title)
        ax.legend()
        fig.savefig(output_dir / name, dpi=180)
        plt.close(fig)

    values, train_accuracy, test_accuracy, norms = np.asarray(regularization).T
    positions = np.arange(len(values))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    axes[0].plot(positions, train_accuracy * 100, "o-", label="Train")
    axes[0].plot(positions, test_accuracy * 100, "s-", label="Test")
    axes[0].set(ylabel="Accuracy (%)", title="Train and test accuracy")
    axes[0].legend()
    axes[1].plot(positions, norms, "o-", color="#1b7f79")
    axes[1].set(ylabel="L2 norm of weights", title="Coefficient shrinkage")
    for ax in axes:
        ax.set_xticks(positions, labels=[f"{value:g}" for value in values])
        ax.set_xlabel("L2 strength (lambda)")
    fig.savefig(output_dir / "regularization.png", dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 3), facecolor="#151e2a")
    fig.text(0.05, 0.90, "$ python logistic_regression.py", color="#a9b6cb",
             family="monospace", fontsize=13, va="top", parse_math=False)
    fig.text(0.05, 0.77, transcript, color="#e5edf5", family="monospace",
             fontsize=12, va="top", linespacing=1.65)
    fig.savefig(output_dir / "gradient_check.png", dpi=160)
    plt.close(fig)


def main(output_dir):
    import matplotlib
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    matplotlib.use("Agg")
    X, y = load_breast_cancer(return_X_y=True)
    train_raw, test_raw, train_y, test_y = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    scaler = StandardScaler().fit(train_raw)
    train, test = scaler.transform(train_raw), scaler.transform(test_raw)
    transcript = check_gradients(train, train_y)
    report_numerical_stability()
    print(f"Dataset: {len(train_y)} train / {len(test_y)} test, {X.shape[1]} features")

    base_lr, base_lam, steps = 0.1, 0.1, 20_000
    w_init = np.zeros(train.shape[1])
    w, b, history = gradient_descent(train, train_y, w_init, 0.0, base_lr, base_lam, steps)
    if not np.isfinite(history).all():
        raise RuntimeError("Baseline training produced non-finite loss.")

    # The reference model is trained separately on exactly the same inputs.
    reference = LogisticRegression(C=1 / base_lam, solver="lbfgs", max_iter=5000, tol=1e-11)
    reference.fit(train, train_y)
    print("\n             train_acc    test_acc   precision      recall          f1         auc")
    # Higher scores now mean more evidence for the malignant class (label 0).
    malignant_scores = -(test @ w + b)
    report_metrics("NumPy", train_y, predict(train, w, b), test_y, predict(test, w, b),
                   malignant_scores)
    report_metrics("sklearn", train_y, reference.predict(train), test_y, reference.predict(test),
                   -reference.decision_function(test))
    ref_w = reference.coef_.ravel()
    similarity = (w @ ref_w) / (np.linalg.norm(w) * np.linalg.norm(ref_w))
    print(f"Weight cosine similarity: {similarity:.6f}")
    print(f"Training objective: NumPy={history[-1]:.6f}, "
          f"sklearn={compute_loss(train, train_y, ref_w, reference.intercept_[0], base_lam):.6f}")

    print("\nLearning rate sweep")
    learning_curves = {}
    for rate in (0.001, 0.01, 0.1, 1.0):
        curve = history if rate == base_lr else gradient_descent(
            train, train_y, w_init, 0.0, rate, base_lam, steps
        )[2]
        learning_curves[f"lr = {rate:g}"] = curve
        report_loss(f"lr={rate:g}", curve)

    print("\nL2 sweep (strength, train accuracy, test accuracy, gap in pp, weight norm)")
    regularization = []
    for lam in (0, 0.01, 0.1, 1, 10):
        weights, bias = (w, b) if lam == base_lam else gradient_descent(
            train, train_y, w_init, 0.0, base_lr, lam, steps
        )[:2]
        train_acc = accuracy_score(train_y, predict(train, weights, bias))
        test_acc = accuracy_score(test_y, predict(test, weights, bias))
        norm = np.linalg.norm(weights)
        regularization.append((lam, train_acc, test_acc, norm))
        print(f"{lam:>6g} {train_acc:.6f} {test_acc:.6f} "
              f"{100 * (train_acc - test_acc):+6.2f} {norm:.6f}")

    print("\nStandardization comparison (lambda=0)")
    scaling_curves = {}
    for label, data in (("Standardized", train), ("Raw", train_raw)):
        # Compare the same unregularized objective in both coordinate systems.
        curve = gradient_descent(data, train_y, w_init, 0.0, base_lr, 0.0, steps)[2]
        scaling_curves[label] = curve
        report_loss(label, curve)

    print("\nMalignant probability threshold demo (threshold, missed malignant, false alarms)")
    p_malignant = sigmoid(malignant_scores)
    for threshold in (0.50, 0.30, 0.10):
        flagged = p_malignant >= threshold
        missed = np.count_nonzero((test_y == 0) & ~flagged)
        false_alarms = np.count_nonzero((test_y == 1) & flagged)
        print(f"{threshold:.2f} {missed:>4} {false_alarms:>4}")

    plot_results(output_dir, transcript, learning_curves, regularization, scaling_curves)
    print(f"Figures saved to {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"),
                        help="directory for experiment figures (default: figures)")
    main(parser.parse_args().output_dir)
