"""Regression models relating Sentinel-2 indices to in-situ chlorophyll-a.

Two directions are fitted:

1. Reproduction of Kislik et al. (2022): a cubic polynomial with the index as
   the response and chl-a as the predictor (Index ~ chl + chl^2 + chl^3),
   evaluated with the adjusted R^2 on the data it was fitted on, as in the
   paper.
2. Prediction: log10(chl-a) as the response and the index as the predictor,
   which is what monitoring needs (estimate chl-a from an image).
"""

from __future__ import annotations
import numpy as np
import pandas as pd


INDICES = ["NDCI", "NDVI", "B8AB4", "B3B2"]


def adjusted_r2(y: np.ndarray, y_hat: np.ndarray, n_predictors: int) -> float:
    """Adjusted R^2 for a model with `n_predictors` terms (excluding the intercept)."""
    n = len(y)
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return 1 - (1 - r2) * (n - 1) / (n - n_predictors - 1)


def fit_paper_cubic(chl: pd.Series, index: pd.Series) -> dict:
    """Paper's model: index = b0 + b1*chl + b2*chl^2 + b3*chl^3 (in-sample)."""
    x, y = chl.to_numpy(float), index.to_numpy(float)
    coefficients = np.polyfit(x, y, deg=3)
    y_hat = np.polyval(coefficients, x)
    return {
        "n": len(y),
        "adj_r2": adjusted_r2(y, y_hat, n_predictors=3),
        "coefficients": coefficients,
    }


def fit_predictive(index: pd.Series, chl: pd.Series, degree: int = 1) -> dict:
    """Predictive model: log10(chl) = polynomial(index) (in-sample).

    Returns R^2, RMSE and MAE on log10(chl-a). An RMSE of 0.3 means the
    estimate is typically off by a factor of about 10**0.3 = 2.
    """
    x = index.to_numpy(float)
    y = np.log10(chl.to_numpy(float))
    coefficients = np.polyfit(x, y, deg=degree)
    y_hat = np.polyval(coefficients, x)
    return {
        "n": len(y),
        "degree": degree,
        "adj_r2": adjusted_r2(y, y_hat, n_predictors=degree),
        "rmse_log10": float(np.sqrt(np.mean((y - y_hat) ** 2))),
        "mae_log10": float(np.mean(np.abs(y - y_hat))),
        "coefficients": coefficients,
    }


def compare_groups(matchups: pd.DataFrame, group_column: str = "type",
                   indices: list[str] = INDICES) -> pd.DataFrame:
    """Fit both models for every index and group; return one row per combination."""
    rows = []
    for index in indices:
        for group, data in matchups.groupby(group_column):
            data = data[[index, "chl"]].dropna()
            paper = fit_paper_cubic(data["chl"], data[index])
            linear = fit_predictive(data[index], data["chl"], degree=1)
            cubic = fit_predictive(data[index], data["chl"], degree=3)
            rows.append({
                "index": index,
                "group": group,
                "n": paper["n"],
                "paper_cubic_adj_r2": paper["adj_r2"],
                "pred_linear_adj_r2": linear["adj_r2"],
                "pred_linear_rmse_log10": linear["rmse_log10"],
                "pred_cubic_adj_r2": cubic["adj_r2"],
                "pred_cubic_rmse_log10": cubic["rmse_log10"],
            })
    return pd.DataFrame(rows)
