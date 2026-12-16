"""Cleaning: stateless, row-level fixes. No statistics are learned here, so no leakage."""
import numpy as np
import pandas as pd

from . import config

MISSING_TOKENS = {"no_information", "NO_INFORMATION", "no_information "}


def fix_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Turn impossible values into NaN (kept as 'unknown', not dropped). Also used at inference."""
    df = df.copy()

    def nan_outside(col, lo, hi):
        if col in df:
            df.loc[~df[col].between(lo, hi), col] = np.nan

    nan_outside("yearConstructed", 1800, 2021)
    nan_outside("lastRefurbish", 1950, 2020)
    nan_outside("floor", -1, 40)
    nan_outside("numberOfFloors", 1, 60)
    nan_outside("thermalChar", 1, 500)          # kWh/(m2*a)
    nan_outside("noParkSpaces", 0, 20)
    if {"floor", "numberOfFloors"} <= set(df.columns):
        bad = df["floor"] > df["numberOfFloors"]
        df.loc[bad, "floor"] = np.nan

    for col in config.CAT_LOW_RAW + config.CAT_HIGH_RAW:
        if col in df:
            df[col] = df[col].astype("object").where(~df[col].isin(MISSING_TOKENS), np.nan)
    if "geo_plz" in df:                          # postcode is a label, not a number
        df["geo_plz"] = df["geo_plz"].map(lambda v: f"{int(v):05d}" if pd.notna(v) else np.nan)
    for col in config.BOOL_RAW:
        if col in df:
            df[col] = df[col].astype(float)
    return df


def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop listings whose size or rent is clearly a data-entry error."""
    ok = df["livingSpace"].between(10, 300) & df["noRooms"].between(1, 10)
    ok &= df[config.TARGET].between(100, 5000)
    rent_per_sqm = df[config.TARGET] / df["livingSpace"]
    ok &= rent_per_sqm.between(2, 60)
    return df[ok]


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Full cleaning step. Returns the clean frame and a log of how many rows each step removed."""
    log = {"raw_rows": len(df)}
    # the same flat re-posted gets a new scoutId, so ignore the id when looking for duplicates
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "scoutId"])
    log["after_dedup"] = len(df)
    df = filter_rows(df)
    log["after_row_filters"] = len(df)
    df = fix_invalid_values(df).reset_index(drop=True)
    return df, log
