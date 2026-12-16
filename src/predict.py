"""Single-listing inference used by the notebook demo and the Gradio app."""
import joblib
import numpy as np
import pandas as pd

from . import config
from .data_prep import fix_invalid_values
from .features import FEATURE_COLS  # noqa: F401  (documents the expected inputs)

RAW_INPUT_COLS = config.RAW_FEATURES


def load_model(name: str = "xgboost"):
    return joblib.load(config.MODELS_DIR / f"{name}.joblib")


def predict_rent(model, listing: dict) -> float:
    """`listing` may omit fields; anything missing is treated as unknown (NaN)."""
    row = {c: listing.get(c, np.nan) for c in RAW_INPUT_COLS}
    row.setdefault("date", "Feb20")
    if pd.isna(row["date"]):
        row["date"] = "Feb20"            # score as of the most recent snapshot
    df = fix_invalid_values(pd.DataFrame([row]))
    return float(model.predict(df)[0])


# ---------------------------------------------------------------------------------------
# Defaults used by the demo app: location-level values the user would not know by heart.
# ---------------------------------------------------------------------------------------
def build_defaults(clean: pd.DataFrame) -> dict:
    """Dropdown choices + per-neighbourhood defaults (postcode, regional price trend, internet speed).

    Location is the strongest signal in the model, so the demo asks for state -> district -> neighbourhood
    and fills the location-level fields a user would not know by heart.
    """
    grp = clean.groupby(["regio1", "geo_krs", "regio3"])
    hoods = grp.agg(n=("baseRent", "size"),
                    geo_plz=("geo_plz", lambda x: x.mode().iloc[0] if x.notna().any() else None),
                    pricetrend=("pricetrend", "median"),
                    telekomUploadSpeed=("telekomUploadSpeed", "median")).reset_index()
    hoods = hoods.sort_values("n", ascending=False)
    out = {
        "states": sorted(clean.regio1.dropna().unique()),
        "districts": {s: sorted(g.geo_krs.unique()) for s, g in hoods.groupby("regio1")},
        "neighbourhoods": {f"{s}|{d}": list(g.regio3) for (s, d), g in hoods.groupby(["regio1", "geo_krs"])},
        "neighbourhood_defaults": {f"{r.regio1}|{r.geo_krs}|{r.regio3}": {
            "geo_plz": r.geo_plz, "pricetrend": r.pricetrend, "telekomUploadSpeed": r.telekomUploadSpeed}
            for r in hoods.itertuples()},
        "picturecount": float(clean.picturecount.median()),
    }
    for col in ["typeOfFlat", "condition", "interiorQual", "heatingType"]:
        out[col] = sorted(clean[col].dropna().unique())
    return out


def save_defaults(clean: pd.DataFrame):
    import json
    config.MODELS_DIR.mkdir(exist_ok=True)
    (config.MODELS_DIR / "choices.json").write_text(json.dumps(build_defaults(clean), ensure_ascii=False, default=float))


def load_defaults() -> dict:
    import json
    return json.loads((config.MODELS_DIR / "choices.json").read_text())
