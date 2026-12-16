"""Reproducible data download + loading."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import config


def download_raw(force: bool = False) -> Path:
    """Fetch the raw CSV into data/raw/ if it is not there already."""
    path = config.DATA_RAW
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return path
    if config.DATA_GDRIVE_ID:
        import gdown
        gdown.download(id=config.DATA_GDRIVE_ID, output=str(path), quiet=False)
    elif config.DATA_URL:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "requests"])
        import requests
        with requests.get(config.DATA_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    else:
        raise FileNotFoundError(
            f"{path} not found and no download source is configured. "
            "Set DATA_GDRIVE_ID or DATA_URL in src/config.py, or place the CSV there manually."
        )
    return path


def load_raw(path: Path | None = None, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load only the columns we need (the free-text columns make the file huge)."""
    path = Path(path) if path else download_raw()
    return pd.read_csv(path, usecols=usecols if usecols is not None else config.USECOLS)


def load_clean() -> pd.DataFrame:
    return pd.read_parquet(config.DATA_CLEAN)
