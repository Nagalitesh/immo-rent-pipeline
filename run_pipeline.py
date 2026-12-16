"""Command-line entry point so the whole pipeline can be re-run without notebooks.

    python run_pipeline.py prep        # load raw CSV -> clean -> data/processed/clean.parquet
    python run_pipeline.py tune        # small XGBoost random search
    python run_pipeline.py train       # fit all models (cached in models/)
    python run_pipeline.py evaluate    # validation table + final test metrics
"""
import argparse

import pandas as pd

from src import config, data_load, data_prep, predict, train


def stage_prep():
    raw = data_load.load_raw()
    clean, log = data_prep.clean_data(raw)
    config.DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(config.DATA_CLEAN)
    pd.Series(log).to_csv(config.METRICS_DIR / "cleaning_log.csv", header=["rows"])
    predict.save_defaults(clean)
    print(log)


def stage_tune():
    splits = train.split_data(data_load.load_clean())
    print(train.tune_xgb(*splits["train"]).head())


def stage_train(only=None):
    splits = train.split_data(data_load.load_clean())
    X, y = splits["train"]
    for name, pipe in train.get_models().items():
        if only and name not in only:
            continue
        train.fit_or_load(name, pipe, X, y)
        print("fitted", name, train.fit_time(name), "s")


def stage_evaluate():
    splits = train.split_data(data_load.load_clean())
    X, y = splits["train"]
    models = {n: train.fit_or_load(n, p, X, y) for n, p in train.get_models().items()}
    val = train.score_on(models, *splits["val"])
    val.to_csv(config.METRICS_DIR / "validation_results.csv")
    print(val.round(2))
    best = val["MAE"].idxmin()
    test = train.score_on({best: models[best]}, *splits["test"])
    test.to_csv(config.METRICS_DIR / "test_results.csv")
    print("\nTEST (chosen model):\n", test.round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "tune", "train", "evaluate"])
    ap.add_argument("--only", nargs="*", help="train only these model names")
    a = ap.parse_args()
    {"prep": stage_prep, "tune": stage_tune, "evaluate": stage_evaluate,
     "train": lambda: stage_train(a.only)}[a.stage]()
