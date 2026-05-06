"""
Coefficient Stability à la Oster (2019)

Python adaptation of the Stata package by gratzt:
  https://github.com/gratzt/Coef-Stability-Oster

Also informed by:
  https://github.com/lmm51315-pixel/Stata-Oster-2019

Reference:
  Oster, E. (2019). Unobservable selection and coefficient stability:
  Theory and evidence. Journal of Business & Economic Statistics, 37(2), 187-204.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from dataclasses import dataclass, field
from typing import Optional, Union


@dataclass
class OsterResult:
    """Results from an Oster (2019) coefficient stability analysis."""

    treatment: str
    beta_simple: float
    r2_simple: float
    beta_full: float
    r2_full: float
    r_max: float
    delta: float

    beta_star: float
    delta_star: float

    # Bootstrap fields (populated when bootstrap=True)
    beta_star_se: Optional[float] = None
    beta_star_ci_low: Optional[float] = None
    beta_star_ci_high: Optional[float] = None
    n_bootstraps: Optional[int] = None
    bootstrap_seed: Optional[int] = None

    def __str__(self) -> str:
        lines = [
            "=" * 55,
            f"  Oster (2019) Coefficient Stability — '{self.treatment}'",
            "=" * 55,
            f"  Simple model:  beta = {self.beta_simple:.4f},  R² = {self.r2_simple:.4f}",
            f"  Full model:    beta = {self.beta_full:.4f},  R² = {self.r2_full:.4f}",
            f"  R_max:         {self.r_max:.4f}",
            f"  Delta:         {self.delta:.4f}",
            "-" * 55,
            f"  Beta* (adjusted):  {self.beta_star:.4f}",
            f"  Delta* (to zero):  {self.delta_star:.4f}",
        ]
        if self.beta_star_se is not None:
            lines += [
                "-" * 55,
                f"  Bootstrap SE:  {self.beta_star_se:.4f}  (n={self.n_bootstraps}, seed={self.bootstrap_seed})",
                f"  95% CI:        [{self.beta_star_ci_low:.4f}, {self.beta_star_ci_high:.4f}]",
            ]
        lines.append("=" * 55)
        return "\n".join(lines)


def _compute_beta_star(
    beta_simple: float,
    beta_full: float,
    r2_simple: float,
    r2_full: float,
    r_max: float,
    delta: float,
) -> float:
    """Oster's bias-adjusted coefficient (Beta*)."""
    return beta_full - delta * (
        (r_max - r2_full) / (r2_full - r2_simple)
    ) * (beta_simple - beta_full)


def _compute_delta_star(
    beta_simple: float,
    beta_full: float,
    r2_simple: float,
    r2_full: float,
    r_max: float,
) -> float:
    """Delta that would make Beta* equal to zero."""
    numerator = beta_full * (r2_full - r2_simple)
    denominator = (beta_simple - beta_full) * (r_max - r2_full)
    if denominator == 0:
        return np.inf
    return numerator / denominator


def _run_ols(
    y: np.ndarray,
    X: np.ndarray,
    cluster: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Fit OLS and return (coefficient on first non-constant column, R²)."""
    model = sm.OLS(y, X)
    if cluster is not None:
        groups = pd.Categorical(cluster).codes
        res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    else:
        res = model.fit()
    # First column after the constant is the treatment
    beta = float(res.params[1])
    r2 = float(res.rsquared)
    return beta, r2


def coef_stability_oster(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    controls: list[str],
    r_max: Optional[float] = None,
    r_max_multiplier: float = 1.3,
    delta: float = 1.0,
    bootstrap: bool = False,
    n_bootstraps: int = 1000,
    seed: Optional[int] = None,
    cluster: Optional[str] = None,
) -> OsterResult:
    """
    Estimate Oster (2019) bias-adjusted coefficient (Beta*) and the selection
    coefficient (Delta*) needed to drive the treatment effect to zero.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing all variables.
    outcome : str
        Name of the dependent variable column.
    treatment : str
        Name of the treatment variable column.
    controls : list[str]
        Names of control variable columns for the full model.
    r_max : float, optional
        Theoretical R² upper bound. If None, set to r_max_multiplier × R²_full,
        capped at 1.0.
    r_max_multiplier : float
        Multiplier applied to R²_full to derive r_max (default 1.3, per Oster).
    delta : float
        Assumed degree of selection on unobservables relative to observables
        (default 1.0).
    bootstrap : bool
        Whether to compute bootstrap standard errors for Beta*.
    n_bootstraps : int
        Number of bootstrap replications (default 1000).
    seed : int, optional
        Random seed for reproducibility.
    cluster : str, optional
        Column name for cluster-robust standard errors.

    Returns
    -------
    OsterResult
    """
    required = [outcome, treatment] + controls + ([cluster] if cluster else [])
    df = data[required].dropna()

    y = df[outcome].to_numpy(dtype=float)
    T = df[treatment].to_numpy(dtype=float)
    C = df[controls].to_numpy(dtype=float)
    clust = df[cluster].to_numpy() if cluster else None

    # Simple model: constant + treatment
    X_simple = sm.add_constant(T, has_constant="add")
    beta_simple, r2_simple = _run_ols(y, X_simple, clust)

    # Full model: constant + treatment + controls
    X_full = sm.add_constant(np.column_stack([T, C]), has_constant="add")
    beta_full, r2_full = _run_ols(y, X_full, clust)

    if r2_full <= r2_simple:
        raise ValueError(
            "R² did not increase from simple to full model. "
            "Check that controls add explanatory power."
        )

    if r_max is None:
        r_max = min(r2_full * r_max_multiplier, 1.0)
    elif r_max <= r2_full:
        raise ValueError("r_max must be greater than R²_full.")

    beta_star = _compute_beta_star(beta_simple, beta_full, r2_simple, r2_full, r_max, delta)
    delta_star = _compute_delta_star(beta_simple, beta_full, r2_simple, r2_full, r_max)

    result = OsterResult(
        treatment=treatment,
        beta_simple=beta_simple,
        r2_simple=r2_simple,
        beta_full=beta_full,
        r2_full=r2_full,
        r_max=r_max,
        delta=delta,
        beta_star=beta_star,
        delta_star=delta_star,
    )

    if bootstrap:
        rng = np.random.default_rng(seed)
        n = len(df)
        boot_beta_stars = np.empty(n_bootstraps)

        for i in range(n_bootstraps):
            idx = rng.integers(0, n, size=n)
            yb, Tb, Cb = y[idx], T[idx], C[idx]
            clb = clust[idx] if clust is not None else None

            Xb_simple = sm.add_constant(Tb, has_constant="add")
            bs_simple, br2_simple = _run_ols(yb, Xb_simple, clb)

            Xb_full = sm.add_constant(np.column_stack([Tb, Cb]), has_constant="add")
            bs_full, br2_full = _run_ols(yb, Xb_full, clb)

            if br2_full <= br2_simple:
                boot_beta_stars[i] = np.nan
                continue

            r_max_b = min(br2_full * r_max_multiplier, 1.0) if r_max is None else r_max
            boot_beta_stars[i] = _compute_beta_star(
                bs_simple, bs_full, br2_simple, br2_full, r_max_b, delta
            )

        valid = boot_beta_stars[~np.isnan(boot_beta_stars)]
        result.beta_star_se = float(np.std(valid, ddof=1))
        result.beta_star_ci_low = float(np.percentile(valid, 2.5))
        result.beta_star_ci_high = float(np.percentile(valid, 97.5))
        result.n_bootstraps = len(valid)
        result.bootstrap_seed = seed

    return result


def coef_stability_oster_from_stats(
    beta_simple: float,
    r2_simple: float,
    beta_full: float,
    r2_full: float,
    r_max: Optional[float] = None,
    r_max_multiplier: float = 1.3,
    delta: float = 1.0,
    treatment: str = "treatment",
) -> OsterResult:
    """
    Estimate Beta* and Delta* from pre-computed summary statistics, without
    access to the underlying data.

    Parameters
    ----------
    beta_simple : float
        Treatment coefficient from the simple model (no controls).
    r2_simple : float
        R² from the simple model.
    beta_full : float
        Treatment coefficient from the full model (with controls).
    r2_full : float
        R² from the full model.
    r_max : float, optional
        Theoretical R² upper bound. Derived from r_max_multiplier if not given.
    r_max_multiplier : float
        Multiplier for r_max derivation (default 1.3).
    delta : float
        Selection assumption (default 1.0).
    treatment : str
        Label for the treatment variable (used in output only).

    Returns
    -------
    OsterResult
    """
    if r2_full <= r2_simple:
        raise ValueError("r2_full must be greater than r2_simple.")

    if r_max is None:
        r_max = min(r2_full * r_max_multiplier, 1.0)
    elif r_max <= r2_full:
        raise ValueError("r_max must be greater than r2_full.")

    beta_star = _compute_beta_star(beta_simple, beta_full, r2_simple, r2_full, r_max, delta)
    delta_star = _compute_delta_star(beta_simple, beta_full, r2_simple, r2_full, r_max)

    return OsterResult(
        treatment=treatment,
        beta_simple=beta_simple,
        r2_simple=r2_simple,
        beta_full=beta_full,
        r2_full=r2_full,
        r_max=r_max,
        delta=delta,
        beta_star=beta_star,
        delta_star=delta_star,
    )
