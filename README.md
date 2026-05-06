# Coef-Stability-Oster (Python)

A Python implementation of the **Oster (2019) coefficient stability** test for
omitted variable bias.

> **Adapted from the Stata package by gratzt:**
> <https://github.com/gratzt/Coef-Stability-Oster>
>
> Also informed by:
> <https://github.com/lmm51315-pixel/Stata-Oster-2019>

---

## Background

When a treatment coefficient changes between a short model (no controls) and a
long model (with controls), Oster (2019) asks: *how much selection on
unobservables would be needed to explain away the effect?*

The method produces two key quantities:

| Quantity | Meaning |
|---|---|
| **Beta\*** | The bias-adjusted coefficient, assuming a given level of selection (`delta`) and a theoretical R² ceiling (`r_max`) |
| **Delta\*** | The selection ratio that would drive the treatment effect exactly to zero |

**Core formula (Oster 2019, eq. 1):**

```
Beta* = Beta_full − δ × [(Rmax − R²_full) / (R²_full − R²_simple)] × (Beta_simple − Beta_full)
```

```
Delta* = [Beta_full × (R²_full − R²_simple)] / [(Beta_simple − Beta_full) × (Rmax − R²_full)]
```

**Rule of thumb:** if `|Delta*| ≥ 1` the result is considered robust to selection
on unobservables of the same magnitude as selection on observables.

**Reference:**
Oster, E. (2019). Unobservable selection and coefficient stability: Theory and
evidence. *Journal of Business & Economic Statistics*, 37(2), 187–204.

---

## Installation

No package installation is needed. Copy `oster.py` into your project and ensure
the dependencies are available:

```bash
pip install numpy pandas statsmodels
```

---

## Usage

### From raw data

```python
import pandas as pd
from oster import coef_stability_oster

df = pd.read_csv("mydata.csv")

result = coef_stability_oster(
    data=df,
    outcome="wage",
    treatment="education",
    controls=["experience", "age", "tenure"],
    r_max=0.75,          # theoretical R² ceiling (default: 1.3 × R²_full)
    delta=1.0,           # selection assumption (1 = equal selection)
    bootstrap=True,      # compute bootstrap SE for Beta*
    n_bootstraps=1000,
    seed=42,
    cluster="firm_id",   # optional: cluster-robust bootstrap
)

print(result)
```

**Output:**

```
=======================================================
  Oster (2019) Coefficient Stability — 'education'
=======================================================
  Simple model:  beta = 0.0821,  R² = 0.1234
  Full model:    beta = 0.0643,  R² = 0.3456
  R_max:         0.7500
  Delta:         1.0000
-------------------------------------------------------
  Beta* (adjusted):  0.0512
  Delta* (to zero):  3.6124
-------------------------------------------------------
  Bootstrap SE:  0.0081  (n=1000, seed=42)
  95% CI:        [0.0353, 0.0671]
=======================================================
```

### From pre-computed summary statistics

If you only have published regression tables (not the raw data):

```python
from oster import coef_stability_oster_from_stats

result = coef_stability_oster_from_stats(
    beta_simple=0.0821,
    r2_simple=0.1234,
    beta_full=0.0643,
    r2_full=0.3456,
    r_max=0.75,
    delta=1.0,
    treatment="education",
)

print(result)
```

---

## API Reference

### `coef_stability_oster`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `data` | `pd.DataFrame` | — | Dataset |
| `outcome` | `str` | — | Dependent variable column |
| `treatment` | `str` | — | Treatment variable column |
| `controls` | `list[str]` | — | Control variable columns |
| `r_max` | `float` | `None` | R² ceiling; auto-derived if `None` |
| `r_max_multiplier` | `float` | `1.3` | Multiplier for auto-derived `r_max` |
| `delta` | `float` | `1.0` | Selection assumption |
| `bootstrap` | `bool` | `False` | Compute bootstrap SE for Beta* |
| `n_bootstraps` | `int` | `1000` | Bootstrap replications |
| `seed` | `int` | `None` | Random seed |
| `cluster` | `str` | `None` | Cluster variable for clustered SE |

### `coef_stability_oster_from_stats`

Same as above but accepts `beta_simple`, `r2_simple`, `beta_full`, `r2_full`
directly instead of a dataset. No bootstrap option (requires raw data).

---

## Example

Run the included example script, which replicates the spirit of `auto_example.do`
from the original Stata package using synthetic data:

```bash
python example.py
```

---

## Differences from the Stata implementation

| Feature | Stata (gratzt) | This Python port |
|---|---|---|
| Regression engine | Stata OLS | `statsmodels` OLS |
| Bootstrap | ✓ | ✓ |
| Clustered SE | ✓ | ✓ |
| From summary stats | — | ✓ (`coef_stability_oster_from_stats`) |
| Language | Stata `.do` | Python 3.10+ |

---

## License

GPL-3.0, matching the original Stata package.
