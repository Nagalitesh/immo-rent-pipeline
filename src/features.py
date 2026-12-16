"""Feature engineering + preprocessing pipelines.

`add_features` is stateless (no fitted statistics), so it is safe to run inside the model
pipeline: the saved model accepts cleaned raw columns and applies the same steps at inference.
Everything that LEARNS from data (imputers, scalers, encoders) is fitted on the training split only,
because it lives inside the sklearn Pipeline.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from . import config

REF_YEAR = 2020
ENGINEERED = [
    "building_age", "years_since_refurb", "sqm_per_room", "floor_ratio",
    "log_living_space", "n_amenities", "listing_period",
]
NUM_COLS = config.NUMERIC_RAW + ENGINEERED
BOOL_COLS = config.BOOL_RAW
CAT_LOW = config.CAT_LOW_RAW
CAT_HIGH = config.CAT_HIGH_RAW
FEATURE_COLS = NUM_COLS + BOOL_COLS + CAT_LOW + CAT_HIGH


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["building_age"] = REF_YEAR - df["yearConstructed"]
    df["years_since_refurb"] = REF_YEAR - df["lastRefurbish"]
    df["sqm_per_room"] = df["livingSpace"] / df["noRooms"].replace(0, np.nan)
    df["floor_ratio"] = df["floor"] / df["numberOfFloors"].replace(0, np.nan)
    df["log_living_space"] = np.log1p(df["livingSpace"])
    df["n_amenities"] = df[config.BOOL_RAW].fillna(0).sum(axis=1)
    df["listing_period"] = df["date"].map(config.PERIOD_MAP)
    return df[FEATURE_COLS]


def _target_encoder() -> TargetEncoder:
    """Cross-fitted target encoding (the encoder never sees a row's own target when encoding it)."""
    from sklearn import __version__ as skv
    from sklearn.model_selection import KFold
    major, minor = (int(x) for x in skv.split(".")[:2])
    if (major, minor) >= (1, 9):   # random_state/shuffle deprecated in favour of a cv splitter
        return TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=config.SEED))
    return TargetEncoder(target_type="continuous", random_state=config.SEED)


def _preprocessor(kind: str) -> ColumnTransformer:
    """kind='tree': no scaling needed, NaN left for the model.  kind='linear': impute + scale."""
    if kind == "linear":
        num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        boolean = "passthrough"
        high = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            _target_encoder(),
            StandardScaler(),
        )
    else:
        num = "passthrough"
        boolean = "passthrough"
        high = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            _target_encoder(),
        )
    low = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False),
    )
    return ColumnTransformer(
        [("num", num, NUM_COLS), ("bool", boolean, BOOL_COLS),
         ("cat_low", low, CAT_LOW), ("cat_high", high, CAT_HIGH)],
        verbose_feature_names_out=False,
    )


def build_pipeline(estimator, kind: str = "tree") -> TransformedTargetRegressor:
    """features -> preprocessing -> model, predicting log(rent) and converting back to EUR."""
    pipe = Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("prep", _preprocessor(kind)),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
