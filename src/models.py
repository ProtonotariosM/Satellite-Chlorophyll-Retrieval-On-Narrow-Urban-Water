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
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold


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


# ---------------------------------------------------------------------------
# Baseline selection and RQ1 (accuracy versus pixel purity)
# ---------------------------------------------------------------------------

# A matchup counts as pure when every pixel is at least 95% water on the
# 20 m grid (the grid of band B5, which NDCI uses)
PURE_THRESHOLD = 0.95


def baseline_matchups(matchups: pd.DataFrame, max_days: int = 0) -> pd.DataFrame:
    """Frozen baseline: matchups within `max_days`, without broken pixels.

    Level-2A over dark water sometimes gives red or red-edge reflectance of
    about zero, which makes NDCI meaningless (|NDCI| close to 1).
    """
    data = matchups[matchups["day_difference"].abs() <= max_days]
    broken = (data["B4"] <= 0.001) | (data["B5"] <= 0.001) | (data["NDCI"].abs() > 0.5)
    return data[~broken].copy()


def add_purity_class(matchups: pd.DataFrame, threshold: float = PURE_THRESHOLD,
                     column: str = "min_water_fraction_20m") -> pd.DataFrame:
    """Add a column `purity`: "pure" if all pixels are >= threshold water, else "mixed"."""
    data = matchups.copy()
    data["purity"] = np.where(data[column] >= threshold, "pure", "mixed")
    return data


def station_bootstrap_spearman(data: pd.DataFrame, x: str = "NDCI", y: str = "chl",
                               n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman rho with a 95% interval from resampling whole stations.

    Samples from one station are not independent, so we resample stations
    (each with all its matchups) instead of single matchups.
    """
    rng = np.random.default_rng(seed)
    stations = [g[[x, y]].to_numpy() for _, g in data.groupby("station")]
    boot = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(stations), len(stations))
        sample = np.concatenate([stations[i] for i in picked])
        boot.append(spearmanr(sample[:, 0], sample[:, 1])[0])
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"n": len(data), "stations": len(stations),
            "rho": spearmanr(data[x], data[y])[0], "rho_low": low, "rho_high": high}


def within_station_spearman(data: pd.DataFrame, x: str = "NDCI", y: str = "chl",
                            min_matchups: int = 15) -> float:
    """Median Spearman rho computed inside each station (stations with enough matchups).

    Removes differences between stations, so it shows whether the index
    follows chl-a changes over time at one place.
    """
    rhos = [spearmanr(g[x], g[y])[0] for _, g in data.groupby("station")
            if len(g) >= min_matchups]
    return float(np.median(rhos)) if rhos else np.nan



def blocked_cv(data: pd.DataFrame, x: str = "NDCI", degree: int = 1,
               group: str = "station", n_splits: int = 5) -> dict:
    """Out-of-sample fit of log10(chl) = polynomial(x), leaving whole stations out.

    Each fold is fitted without some stations and tested on them, so the
    score shows how well the model works at a station it has never seen.
    """
    n_splits = min(n_splits, data[group].nunique())
    x_values = data[x].to_numpy(float)
    y = np.log10(data["chl"].to_numpy(float))
    predicted = np.empty_like(y)
    for train, test in GroupKFold(n_splits=n_splits).split(x_values, y, data[group]):
        coefficients = np.polyfit(x_values[train], y[train], deg=degree)
        predicted[test] = np.polyval(coefficients, x_values[test])
    residual = y - predicted
    return {
        "cv_r2": 1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2),
        "cv_rmse_log10": float(np.sqrt(np.mean(residual**2))),
    }


def closest_image_per_sample(data: pd.DataFrame) -> pd.DataFrame:
    """Keep one image per sample: the closest in time, then the one with most pixels."""
    return (data.assign(abs_days=data["day_difference"].abs())
            .sort_values(["abs_days", "n_pixels"], ascending=[True, False])
            .drop_duplicates("sample_id")
            .drop(columns="abs_days"))


def correlation_table(data: pd.DataFrame, by: list[str], x: str = "NDCI",
                      n_boot: int = 2000) -> pd.DataFrame:
    """One row per group: rho with station-bootstrap interval, within-station rho, linear fit."""
    rows = []
    for key, group in data.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        linear = fit_predictive(group[x], group["chl"], degree=1)
        rows.append({
            **dict(zip(by, key)),
            **station_bootstrap_spearman(group, x=x, n_boot=n_boot),
            "within_station_rho": within_station_spearman(group, x=x),
            "linear_adj_r2": linear["adj_r2"],
            "rmse_log10": linear["rmse_log10"],
            **blocked_cv(group, x=x),
        })
    return pd.DataFrame(rows)
