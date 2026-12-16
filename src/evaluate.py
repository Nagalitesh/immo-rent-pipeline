"""Metrics, plots, error analysis and interpretation."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import config


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MedianAPE_%": float(np.median(ape) * 100),
        "Within20%": float((ape <= 0.2).mean() * 100),
    }


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


def plot_pred_vs_actual(y_true, y_pred, name="pred_vs_actual", title="Predicted vs actual base rent"):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.hexbin(y_true, y_pred, gridsize=60, bins="log", cmap="viridis", extent=(0, 3000, 0, 3000))
    ax.plot([0, 3000], [0, 3000], "r--", lw=1)
    ax.set(xlabel="Actual rent (EUR)", ylabel="Predicted rent (EUR)", title=title)
    _save(fig, name)
    return fig


def plot_residuals(y_true, y_pred, name="residuals"):
    resid = np.asarray(y_pred) - np.asarray(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(resid, bins=100, range=(-800, 800), color="steelblue")
    axes[0].axvline(0, color="r", ls="--")
    axes[0].set(title="Residuals (predicted - actual)", xlabel="EUR")
    axes[1].scatter(y_pred, resid, s=2, alpha=0.15)
    axes[1].axhline(0, color="r", ls="--")
    axes[1].set(title="Residuals vs predicted", xlabel="Predicted (EUR)", ylabel="Residual (EUR)",
                xlim=(0, 3000), ylim=(-1500, 1500))
    _save(fig, name)
    return fig


def error_by_group(X: pd.DataFrame, y_true, y_pred, col: str, min_n=200, bins=None) -> pd.DataFrame:
    d = pd.DataFrame({"g": pd.cut(X[col], bins) if bins is not None else X[col].values,
                      "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    d["abs_err"] = (d.p - d.y).abs()
    d["ape"] = d.abs_err / d.y * 100
    d["bias"] = d.p - d.y
    out = d.groupby("g", observed=True).agg(n=("y", "size"), mean_rent=("y", "mean"),
                                            MAE=("abs_err", "mean"), MedianAPE=("ape", "median"), bias=("bias", "mean"))
    return out[out.n >= min_n].sort_values("MAE", ascending=False)


def plot_group_error(table: pd.DataFrame, title: str, name: str, top=15):
    t = table.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(t) + 1))
    ax.barh(t.index.astype(str), t.MAE, color="indianred")
    ax.set(title=title, xlabel="MAE (EUR)")
    _save(fig, name)
    return fig


def permutation_importance_table(model, X, y, n=5000, repeats=3) -> pd.DataFrame:
    """Permutation importance on RAW input columns (scored on the original EUR scale)."""
    Xs = X.sample(min(n, len(X)), random_state=config.SEED)
    ys = y.loc[Xs.index]
    r = permutation_importance(model, Xs, ys, scoring="neg_mean_absolute_error",
                               n_repeats=repeats, random_state=config.SEED, n_jobs=1)
    return (pd.DataFrame({"feature": Xs.columns, "MAE_increase": r.importances_mean, "std": r.importances_std})
            .sort_values("MAE_increase", ascending=False).reset_index(drop=True))


def plot_importance(table: pd.DataFrame, name="permutation_importance", top=20):
    t = table.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(t) + 1))
    ax.barh(t.feature, t.MAE_increase, xerr=t["std"], color="teal")
    ax.set(title="Permutation importance (MAE increase when shuffled)", xlabel="EUR")
    _save(fig, name)
    return fig


def shap_summary(fitted_ttr, X, n=2000, name="shap_summary"):
    """SHAP for the tree model inside the fitted pipeline (values are in log-rent units)."""
    import shap
    pipe = fitted_ttr.regressor_
    Xs = X.sample(min(n, len(X)), random_state=config.SEED)
    Xt = pipe[:-1].transform(Xs)
    names = pipe.named_steps["prep"].get_feature_names_out()
    Xt = pd.DataFrame(Xt, columns=names)
    sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)
    plt.figure()
    shap.summary_plot(sv, Xt, show=False, max_display=20)
    fig = plt.gcf()
    _save(fig, name)
    return fig
