"""Splitting, model definitions, caching, cross-validation and tuning."""
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from xgboost import XGBRegressor

from . import config
from .evaluate import regression_metrics
from .features import build_pipeline


def split_data(df: pd.DataFrame, val_size=0.15, test_size=0.15):
    """Random 70/15/15 split. The split happens BEFORE any encoder/scaler is fitted."""
    X, y = df.drop(columns=[config.TARGET]), df[config.TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=test_size, random_state=config.SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1 - test_size), random_state=config.SEED)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


XGB_DEFAULT = dict(n_estimators=500, learning_rate=0.08, max_depth=8, subsample=0.8,
                   colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0)


def xgb_params() -> dict:
    """Tuned params if tuning has been run, else sensible defaults."""
    p = config.METRICS_DIR / "xgb_best_params.json"
    return json.loads(p.read_text()) if p.exists() else XGB_DEFAULT


def make_xgb(**overrides):
    params = {**xgb_params(), **overrides}
    return XGBRegressor(tree_method="hist", n_jobs=-1, random_state=config.SEED, **params)


def get_models() -> dict:
    """name -> unfitted pipeline."""
    return {
        "Baseline (global median)": build_pipeline(DummyRegressor(strategy="median"), "tree"),
        "Ridge (linear)": build_pipeline(Ridge(alpha=10.0), "linear"),
        "Random Forest": build_pipeline(
            RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.5,
                                  max_samples=0.4, n_jobs=-1, random_state=config.SEED), "tree"),
        "HistGradientBoosting": build_pipeline(
            HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                          random_state=config.SEED), "tree"),
        "XGBoost": build_pipeline(make_xgb(), "tree"),
    }


def _slug(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")


def fit_or_load(name: str, pipeline, X, y, retrain: bool = False):
    """Fit once and cache to models/. Protects against Colab disconnects and speeds re-runs."""
    path = config.MODELS_DIR / f"{_slug(name)}.joblib"
    timing = config.METRICS_DIR / f"fit_time_{_slug(name)}.txt"
    if path.exists() and not retrain:
        return joblib.load(path)
    t0 = time.time()
    pipeline.fit(X, y)
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, path, compress=3)
    timing.write_text(f"{time.time() - t0:.1f}")
    return pipeline


def fit_time(name: str) -> float:
    p = config.METRICS_DIR / f"fit_time_{_slug(name)}.txt"
    return float(p.read_text()) if p.exists() else float("nan")


def score_on(models: dict, X, y) -> pd.DataFrame:
    rows = []
    for name, m in models.items():
        rows.append({"model": name, **regression_metrics(y, m.predict(X)), "fit_seconds": fit_time(name)})
    return pd.DataFrame(rows).set_index("model")


def cv_subsample(pipelines: dict, X, y, n=30_000, folds=3) -> pd.DataFrame:
    """k-fold CV on a subsample of the TRAIN split only (full CV for every model is slow)."""
    idx = X.sample(min(n, len(X)), random_state=config.SEED).index
    Xs, ys = X.loc[idx], y.loc[idx]
    kf = KFold(folds, shuffle=True, random_state=config.SEED)
    rows = []
    for name, pipe in pipelines.items():
        res = cross_validate(pipe, Xs, ys, cv=kf, n_jobs=1,
                             scoring={"mae": "neg_mean_absolute_error", "r2": "r2"})
        rows.append({"model": name, "cv_MAE_mean": -res["test_mae"].mean(), "cv_MAE_std": res["test_mae"].std(),
                     "cv_R2_mean": res["test_r2"].mean(), "cv_R2_std": res["test_r2"].std()})
    return pd.DataFrame(rows).set_index("model")


def tune_xgb(X, y, n=30_000, n_iter=8, folds=3) -> pd.DataFrame:
    """Small randomised search for XGBoost on a train subsample. Saves best params to reports/metrics."""
    idx = X.sample(min(n, len(X)), random_state=config.SEED).index
    Xs, ys = X.loc[idx], y.loc[idx]
    pipe = build_pipeline(XGBRegressor(tree_method="hist", n_jobs=-1, random_state=config.SEED), "tree")
    space = {
        "regressor__model__n_estimators": randint(200, 500),
        "regressor__model__learning_rate": loguniform(0.04, 0.2),
        "regressor__model__max_depth": randint(5, 11),
        "regressor__model__min_child_weight": randint(1, 10),
        "regressor__model__subsample": uniform(0.6, 0.4),
        "regressor__model__colsample_bytree": uniform(0.5, 0.5),
        "regressor__model__reg_lambda": loguniform(0.5, 10),
    }
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=KFold(folds, shuffle=True, random_state=config.SEED),
                                scoring="neg_mean_absolute_error", random_state=config.SEED, n_jobs=1, refit=False)
    search.fit(Xs, ys)
    best = {k.split("__")[-1]: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (config.METRICS_DIR / "xgb_best_params.json").write_text(json.dumps(best, indent=2))
    res = pd.DataFrame(search.cv_results_)
    res = res[[c for c in res.columns if c.startswith("param_") or c in ("mean_test_score", "std_test_score", "rank_test_score")]]
    res.columns = [c.replace("param_regressor__model__", "") for c in res.columns]
    res["mean_test_score"] = -res["mean_test_score"]
    res = res.rename(columns={"mean_test_score": "cv_MAE", "std_test_score": "cv_MAE_std"}).sort_values("rank_test_score")
    res.to_csv(config.METRICS_DIR / "xgb_search_results.csv", index=False)
    return res
