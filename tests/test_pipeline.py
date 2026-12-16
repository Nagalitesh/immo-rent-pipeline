import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from src import config
from src.data_prep import filter_rows, fix_invalid_values
from src.features import FEATURE_COLS, add_features, build_pipeline


def _row(**kw):
    base = {c: np.nan for c in config.RAW_FEATURES}
    base.update({c: False for c in config.BOOL_RAW})
    base.update(livingSpace=60.0, noRooms=2.0, date="Feb20", geo_plz=10115, baseRent=600.0,
                regio1="Berlin", geo_krs="Berlin", regio3="Mitte")
    base.update(kw)
    return pd.DataFrame([base])


def test_invalid_values_become_nan():
    out = fix_invalid_values(_row(yearConstructed=2090, floor=999, thermalChar=0.1))
    assert out[["yearConstructed", "floor", "thermalChar"]].isna().all().all()


def test_postcode_is_zero_padded_string():
    assert fix_invalid_values(_row(geo_plz=1097)).geo_plz.iloc[0] == "01097"


def test_row_filter_removes_entry_errors():
    df = pd.concat([_row(), _row(baseRent=9_999_999.0), _row(livingSpace=111_111.0)])
    assert len(filter_rows(df)) == 1


def test_add_features_columns_and_no_target():
    f = add_features(fix_invalid_values(_row(yearConstructed=2000.0)))
    assert list(f.columns) == FEATURE_COLS and "baseRent" not in f.columns
    assert f.building_age.iloc[0] == 20


def test_pipeline_fits_and_predicts_positive():
    df = pd.concat([fix_invalid_values(_row(baseRent=float(300 + 10 * i), livingSpace=30.0 + i)) for i in range(30)])
    X, y = df.drop(columns="baseRent"), df.baseRent
    pipe = build_pipeline(DummyRegressor(strategy="median")).fit(X, y)
    assert (pipe.predict(X) > 0).all()
