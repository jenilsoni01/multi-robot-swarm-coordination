from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.io import arff

TARGET_CANDIDATES = [
    "class",
    "label",
    "target",
    "behavior",
    "behaviour",
    "swarm_behavior",
    "swarm_behaviour",
    "y",
]

SUPPORTED_DATA_SUFFIXES = {".csv", ".arff", ".txt", ".data"}


def _normalize_column_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def _decode_object_bytes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda value: value.decode("utf-8")
                if isinstance(value, (bytes, bytearray))
                else value
            )
    return df


def _load_text_table(path: Path) -> pd.DataFrame:
    # Try common CSV separators before falling back to generic parsing.
    for separator in [",", ";", "\t", "|"]:
        try:
            df = pd.read_csv(path, sep=separator, low_memory=False)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue

    return pd.read_csv(path, sep=None, engine="python", low_memory=False)


def load_dataframe(data_path: str | Path) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".arff":
        raw, _ = arff.loadarff(path)
        df = pd.DataFrame(raw)
    else:
        df = _load_text_table(path)

    df = _decode_object_bytes(df)
    df.columns = [_normalize_column_name(c) for c in df.columns]
    return df


def resolve_data_paths(data_path: str | Path) -> List[Path]:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")

    if path.is_file():
        return [path]

    files = [
        p
        for p in sorted(path.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_DATA_SUFFIXES
    ]
    if not files:
        raise FileNotFoundError(
            f"No supported data files found in directory: {path}. "
            f"Expected one of: {sorted(SUPPORTED_DATA_SUFFIXES)}"
        )

    return files


def infer_target_column(df: pd.DataFrame) -> str:
    lower_columns = {c.lower(): c for c in df.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate in lower_columns:
            return lower_columns[candidate]

    name_matches = [
        c
        for c in df.columns
        if "class" in c.lower() or "label" in c.lower() or "behavior" in c.lower()
    ]
    if name_matches:
        return name_matches[0]

    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if len(non_numeric) == 1:
        return non_numeric[0]

    return df.columns[-1]


def preprocess_xy(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    work = df.copy()
    work = work.dropna(how="all")
    work = work.drop_duplicates()

    y = work[target_col].astype(str).str.strip()
    x = work.drop(columns=[target_col]).copy()

    for col in x.columns:
        if pd.api.types.is_bool_dtype(x[col]):
            x[col] = x[col].astype(int)

    object_cols = x.select_dtypes(include=["object", "category"]).columns
    for col in object_cols:
        x[col] = pd.factorize(x[col].astype(str))[0]

    x = x.apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.fillna(x.median(numeric_only=True))
    x = x.fillna(0.0)

    y = y.replace("", np.nan).fillna("unknown")

    return x, y
