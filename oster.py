import numpy as np

def calculate_oster_from_stats(beta_short, r_short, beta_long, r_long, delta=1.0, r_max_mult=1.3):
    """
    Calculates Oster's beta* and delta* using point estimates.
    
    Parameters:
    beta_short: Coefficient from regression without controls
    r_short: R-squared from regression without controls
    beta_long: Coefficient from regression with controls (from your table)
    r_long: R-squared from regression with controls (from your table)
    delta: Degree of selection (default is 1.0)
    r_max_mult: Multiplier for R_max (standard is 1.3)
    """
    
    # Calculate R_max (capped at 1.0)
    r_max = min(r_long * r_max_mult, 1.0)
    
    # Oster's formula for Beta* (bias-adjusted coefficient)
    # Beta* = Beta_long - delta * (Beta_short - Beta_long) * (R_max - R_long) / (R_long - R_short)
    
    beta_diff = beta_short - beta_long
    r_diff_max = r_max - r_long
    r_diff_models = r_long - r_short
    
    if r_diff_models <= 0:
        return "Error: R-squared did not increase in the long model."

    beta_star = beta_long - delta * (beta_diff * (r_diff_max / r_diff_models))
    
    # Calculate Delta* (selection required to make beta = 0)
    # Delta* = (Beta_long * (R_long - R_short)) / ((Beta_short - Beta_long) * (R_max - R_long))
    
    delta_star = (beta_long * r_diff_models) / (beta_diff * r_diff_max)
    
    return {
        "Beta* (Adjusted)": round(beta_star, 6),
        "Delta* (to zero)": round(delta_star, 6),
        "R_max used": round(r_max, 6)
    }
