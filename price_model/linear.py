"""Ordinary least squares and batch gradient descent, implemented with NumPy.

There are deliberately no scikit-learn imports in this module.
The objective is J(theta) = ||X theta - y||^2 / (2 m).
"""
from __future__ import annotations

import numpy as np


def _validate(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or len(y) != X.shape[0] or X.shape[0] == 0:
        raise ValueError("X must be a nonempty matrix with one row per target.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("The design matrix and target must contain finite values.")
    return X, y


def loss_and_gradient(X, y, theta):
    """Return half-MSE and its analytic gradient."""
    X, y = _validate(X, y)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (X.shape[1],):
        raise ValueError("theta must have one value per design column.")
    residual = X @ theta - y
    return float(residual @ residual / (2 * len(y))), X.T @ residual / len(y)


def normal_equation(X, y):
    """theta = pinv(X.T X) X.T y; pseudoinverse avoids direct inversion.

    This is the syllabus Normal Equation. Forming X.T X squares the condition
    number; SVD/QR on X directly is preferred for ill-conditioned production data.
    The shipped pipeline standardizes and checks the design condition number.
    """
    X, y = _validate(X, y)
    return np.linalg.pinv(X.T @ X) @ (X.T @ y)


def gradient_descent(X, y, learning_rate=None, max_iterations=30000, tolerance=1e-9):
    """Full-batch gradient descent from zeros, with a stable train-only step size.

    L is the largest eigenvalue of X.T X/m, the Hessian of half-MSE.
    alpha=0.8/L is below the 2/L convergence bound for a quadratic objective.
    This calculation chooses a step size; it does not solve for theta.
    """
    X, y = _validate(X, y)
    if max_iterations < 1 or tolerance <= 0:
        raise ValueError("max_iterations and tolerance must be positive.")
    hessian = X.T @ X / len(y)
    L = float(np.linalg.eigvalsh(hessian).max())
    if L <= 0:
        raise ValueError("X must contain at least one nonzero column.")
    alpha = float(0.8 / L if learning_rate is None else learning_rate)
    if not np.isfinite(alpha) or not 0 < alpha < 2 / L:
        raise ValueError(f"learning_rate must be between 0 and {2/L:.6g}.")
    theta = np.zeros(X.shape[1], dtype=float)
    history = []
    converged = False
    for iteration in range(max_iterations + 1):
        cost, gradient = loss_and_gradient(X, y, theta)
        norm = float(np.max(np.abs(gradient)))
        if iteration < 50 or iteration % 10 == 0 or norm <= tolerance or iteration == max_iterations:
            history.append({"iteration": iteration, "half_mse": cost, "gradient_inf_norm": norm})
        if norm <= tolerance:
            converged = True
            break
        if iteration == max_iterations:
            break
        theta -= alpha * gradient
    return theta, {
        "iterations": iteration, "converged": converged, "learning_rate": alpha,
        "gradient_inf_norm": norm, "tolerance": tolerance, "hessian_largest_eigenvalue": L,
        "objective": "half mean squared error in lakh INR squared", "history": history,
    }


def regression_metrics(y_true, y_pred):
    """Metrics computed from definitions, with explicit constant-target R²."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape or len(y_true) == 0:
        raise ValueError("Targets and predictions must be nonempty and have equal shapes.")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Targets and predictions must be finite.")
    errors = y_true - y_pred
    mse = float(np.mean(errors ** 2))
    ss_total = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = None if ss_total == 0 else float(1 - np.sum(errors ** 2) / ss_total)
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(errors))), "r2": r2}
