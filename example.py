"""
example.py — Demonstrates coef_stability_oster using synthetic data.

This mirrors the auto_example.do from the original Stata package:
  https://github.com/gratzt/Coef-Stability-Oster
"""

import numpy as np
import pandas as pd
from oster import coef_stability_oster, coef_stability_oster_from_stats


def make_auto_like_dataset(n: int = 74, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic dataset loosely inspired by Stata's auto dataset.
    Outcome  : mpg           (miles per gallon)
    Treatment: gear_ratio
    Controls : price, weight, length, displacement
    Cluster  : company       (vehicle manufacturer group)
    """
    rng = np.random.default_rng(seed)
    price        = rng.normal(6165, 3000, n)
    weight       = rng.normal(3019, 777, n)
    length       = rng.normal(187, 22, n)
    displacement = rng.normal(197, 91, n)
    gear_ratio   = rng.normal(3.0, 0.5, n)
    company      = rng.integers(0, 10, n)   # 10 manufacturer groups

    # True DGP: mpg depends on gear_ratio and weight (weight is omitted in simple model)
    mpg = (
        30
        + 2.0 * gear_ratio
        - 0.004 * weight
        - 0.001 * displacement
        + rng.normal(0, 2, n)
    )

    return pd.DataFrame(
        dict(
            mpg=mpg,
            gear_ratio=gear_ratio,
            price=price,
            weight=weight,
            length=length,
            displacement=displacement,
            company=company,
        )
    )


def main():
    df = make_auto_like_dataset()

    controls = ["price", "weight", "length", "displacement"]

    # ── Example 1: full data, standard errors from OLS ────────────────────────
    print("\n── Example 1: Data-based, no bootstrap ──────────────────────────────")
    result1 = coef_stability_oster(
        data=df,
        outcome="mpg",
        treatment="gear_ratio",
        controls=controls,
        r_max=0.75,
        delta=1.0,
    )
    print(result1)

    # ── Example 2: bootstrap standard errors ──────────────────────────────────
    print("\n── Example 2: Data-based, with bootstrap SE ─────────────────────────")
    result2 = coef_stability_oster(
        data=df,
        outcome="mpg",
        treatment="gear_ratio",
        controls=controls,
        r_max=0.75,
        delta=1.0,
        bootstrap=True,
        n_bootstraps=500,
        seed=123,
    )
    print(result2)

    # ── Example 3: cluster-robust bootstrap ───────────────────────────────────
    print("\n── Example 3: Clustered standard errors, with bootstrap ─────────────")
    result3 = coef_stability_oster(
        data=df,
        outcome="mpg",
        treatment="gear_ratio",
        controls=controls,
        r_max=0.75,
        delta=1.0,
        bootstrap=True,
        n_bootstraps=500,
        seed=123,
        cluster="company",
    )
    print(result3)

    # ── Example 4: from pre-computed summary statistics ───────────────────────
    print("\n── Example 4: From summary statistics only ──────────────────────────")
    result4 = coef_stability_oster_from_stats(
        beta_simple=1.314,
        r2_simple=0.31,
        beta_full=0.921,
        r2_full=0.55,
        r_max=0.75,
        delta=0.5,
        treatment="gear_ratio",
    )
    print(result4)


if __name__ == "__main__":
    main()
