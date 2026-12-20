"""Load and clean the four UCI heart disease datasets.

The UCI "Heart Disease" collection (Janosi, Steinbrunn, Pfisterer & Detrano, 1988,
doi:10.24432/C52P4X) holds patients from four hospitals. Each `processed.*.data` file has
14 comma-separated columns, no header, and "?" for missing values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

SITES = {
    "cleveland": "processed.cleveland.data",
    "hungary": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va_long_beach": "processed.va.data",
}

SITE_LABELS = {
    "cleveland": "Cleveland (USA)",
    "hungary": "Budapest (Hungary)",
    "switzerland": "Zurich & Basel (Switzerland)",
    "va_long_beach": "Long Beach VA (USA)",
}

FEATURES = COLUMNS[:-1]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]

# Values that are physiologically impossible and were used as placeholders for "not measured"
IMPOSSIBLE_ZERO = ["chol", "trestbps"]


def read_site(path: str | Path, site: str) -> pd.DataFrame:
    """Read one raw UCI file into a DataFrame with named columns and a `site` column."""
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?", skipinitialspace=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    df["site"] = site
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules shared by every analysis.

    - 0 mg/dL cholesterol and 0 mm Hg blood pressure are impossible: treat them as missing.
    - Rows without a diagnosis label are dropped.
    - target = 1 when num > 0 (any degree of narrowing), else 0.
    Missing feature values are kept as NaN; the model pipelines impute them.
    """
    df = df.copy()
    for col in IMPOSSIBLE_ZERO:
        df.loc[df[col] == 0, col] = np.nan
    df = df.dropna(subset=["num"])
    df["target"] = (df["num"] > 0).astype(int)
    return df.reset_index(drop=True)


def load_all(raw_dir: str | Path) -> pd.DataFrame:
    """Load and clean all four sites from a folder holding the processed.*.data files."""
    raw_dir = Path(raw_dir)
    missing = [f for f in SITES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing data files in {raw_dir}: {missing}. "
            "Download https://archive.ics.uci.edu/static/public/45/heart+disease.zip "
            "and copy the four processed.*.data files into data/raw/."
        )
    frames = [read_site(raw_dir / fname, site) for site, fname in SITES.items()]
    return clean(pd.concat(frames, ignore_index=True))


def missingness_by_site(df: pd.DataFrame) -> pd.DataFrame:
    """Share of missing values per feature (rows) and site (columns)."""
    return df.groupby("site")[FEATURES].apply(lambda g: g.isna().mean()).T
