"""Paired tests with Holm correction, reported as the journal requires."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_t(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    n = len(diff)
    if n < 2:
        return {"n": n, "mean_diff": float(diff.mean()) if n else np.nan, "t": np.nan, "df": 0, "p": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    if np.all(diff == 0):
        return {"n": n, "mean_diff": 0.0, "t": 0.0, "df": n - 1, "p": 1.0, "ci95_low": 0.0, "ci95_high": 0.0}
    t, p = stats.ttest_rel(a, b)
    margin = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    return {
        "n": n,
        "mean_diff": float(diff.mean()),
        "t": float(t),
        "df": n - 1,
        "p": float(p),
        "ci95_low": float(diff.mean() - margin),
        "ci95_high": float(diff.mean() + margin),
    }


def permutation_paired(a: np.ndarray, b: np.ndarray, max_exact: int = 16) -> float:
    """Exact two-sided sign-flip permutation test on paired differences.

    Under the null hypothesis each seed's difference is equally likely to have either sign, so
    all 2^n sign patterns are enumerated. It makes no normality assumption; with n seeds the
    smallest attainable p value is 2 / 2^n (0.0625 for n = 5, 0.002 for n = 10).
    """
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = len(diff)
    if n == 0 or np.all(diff == 0):
        return 1.0
    if n > max_exact:
        raise ValueError(f"Exact enumeration of 2^{n} sign patterns is not supported")
    signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    observed = abs(diff.sum())
    # A small tolerance keeps ties from being lost to floating-point error.
    return float(np.mean(np.abs(signs @ diff) >= observed - 1e-12))


def shapiro_p(a: np.ndarray, b: np.ndarray) -> float:
    """Shapiro-Wilk p value of the paired differences, reported to justify the t-test."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    if len(diff) < 3 or np.ptp(diff) == 0:
        return float("nan")
    return float(stats.shapiro(diff).pvalue)


def paired_tests(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired t-test with its confidence interval, plus the two checks the journal asks for."""
    return {**paired_t(a, b), "p_perm": permutation_paired(a, b), "shapiro_p": shapiro_p(a, b)}


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p values, returned in the input order."""
    p = np.asarray(p_values, float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[index]))
        out[index] = running
    return out.tolist()


def format_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    if p < 0.001:
        return "p < 0.001"
    if p > 0.99:
        return "p > 0.99"
    return f"p = {p:.3f}"


def value_range(values, digits: int = 4) -> str:
    """Minimum and maximum, which the journal prefers to the SD for small samples."""
    values = np.asarray(values, float)
    return f"[{values.min():.{digits}f}, {values.max():.{digits}f}]"


def mean_sd(values, digits: int = 4) -> str:
    values = np.asarray(values, float)
    sd = values.std(ddof=1) if len(values) > 1 else float("nan")
    return f"{values.mean():.{digits}f} ± {sd:.{digits}f}"
