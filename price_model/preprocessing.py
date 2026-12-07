"""Deterministic, train-only imputation, encoding, and standardization."""
from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE_YEAR = 2020
CATEGORIES = {
    "fuel": ["Petrol", "Diesel", "CNG", "LPG"],
    "seller_type": ["Individual", "Dealer", "Trustmark Dealer"],
    "transmission": ["Manual", "Automatic"],
    "owner": ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
}
NUMERIC_FEATURES = ["age_years", "distance_10k_km"]
INPUT_COLUMNS = ["year", "km_driven", *CATEGORIES]
REQUIRED_COLUMNS = ["name", "year", "selling_price", "km_driven", *CATEGORIES]


def clean_data(frame, reference_year=REFERENCE_YEAR):
    """Remove exact source duplicates and invalid/scope-excluded rows before split.

    No thresholds, means, medians, category frequencies or target outlier rules
    are learned here. Missing predictor values remain missing for train-only
    imputation later. The single Electric record is excluded by declared scope.
    """
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    df = frame[REQUIRED_COLUMNS].copy()
    raw_rows = len(df)
    df.insert(0, "source_row", np.arange(raw_rows, dtype=int))
    for col in ["name", *CATEGORIES]:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    for col in ["year", "km_driven", "selling_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    duplicates = df.duplicated(subset=REQUIRED_COLUMNS)
    duplicates_removed = int(duplicates.sum())
    df = df.loc[~duplicates].copy()
    invalid = (~np.isfinite(df["selling_price"])) | (df["selling_price"] <= 0)
    invalid |= df["year"].notna() & ((df["year"] < 1900) | (df["year"] > reference_year) | (df["year"] % 1 != 0) | ~np.isfinite(df["year"]))
    invalid |= df["km_driven"].notna() & ((df["km_driven"] < 0) | ~np.isfinite(df["km_driven"]))
    invalid_rows_removed = int(invalid.sum())
    df = df.loc[~invalid].copy()
    unsupported = pd.Series(False, index=df.index)
    for col, options in CATEGORIES.items():
        unsupported |= df[col].notna() & ~df[col].isin(options)
    unsupported_rows_removed = int(unsupported.sum())
    excluded_categories = {col: sorted(df.loc[df[col].notna() & ~df[col].isin(opts), col].astype(str).unique().tolist()) for col, opts in CATEGORIES.items()}
    df = df.loc[~unsupported].reset_index(drop=True)
    audit = {
        "raw_rows": raw_rows, "duplicates_removed": duplicates_removed,
        "invalid_rows_removed": invalid_rows_removed,
        "unsupported_rows_removed": unsupported_rows_removed, "clean_rows": len(df),
        "excluded_categories": excluded_categories,
        "missing_predictor_cells_after_cleaning": int(df[INPUT_COLUMNS].isna().sum().sum()),
        "reference_year": int(reference_year),
    }
    if len(df) < 50:
        raise ValueError("At least 50 valid, distinct, in-scope listings are required.")
    return df, audit


def split_indices(n_rows, test_fraction=0.2, seed=42):
    """A reproducible random holdout, without calling sklearn's split helpers."""
    if n_rows < 2 or not 0 < test_fraction < 1:
        raise ValueError("Need at least two rows and a test fraction strictly between 0 and 1.")
    permutation = np.random.default_rng(seed).permutation(n_rows)
    n_test = min(n_rows - 1, max(1, int(np.ceil(n_rows * test_fraction))))
    return permutation[n_test:], permutation[:n_test]


class Preprocessor:
    """Learn medians, modes, means, and population SDs from training rows only."""
    def __init__(self, reference_year=REFERENCE_YEAR):
        self.reference_year = int(reference_year)
        self.state = None

    def _raw_features(self, frame):
        if self.state is None:
            raise ValueError("Fit the preprocessor before transforming data.")
        numeric = frame[["year", "km_driven"]].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.fillna(self.state["numeric_medians"])
        columns = [self.reference_year - numeric["year"].to_numpy(float), numeric["km_driven"].to_numpy(float) / 10000]
        names = list(NUMERIC_FEATURES)
        for col, options in CATEGORIES.items():
            values = frame[col].astype("string").str.strip().replace("", pd.NA).fillna(self.state["categorical_modes"][col])
            if (~values.isin(options)).any():
                raise ValueError(f"Unsupported {col}: {values[~values.isin(options)].iloc[0]}")
            for level in options[1:]:
                names.append(f"{col}={level}")
                columns.append((values == level).to_numpy(float))
        raw = np.column_stack(columns)
        if not np.isfinite(raw).all():
            raise ValueError("Predictor values must be finite after imputation.")
        return raw, names

    def fit(self, training_frame):
        if len(training_frame) == 0:
            raise ValueError("Training data cannot be empty.")
        medians = training_frame[["year", "km_driven"]].apply(pd.to_numeric, errors="coerce").median()
        if medians.isna().any():
            raise ValueError("Each numeric feature needs at least one training value.")
        modes = {}
        for col, options in CATEGORIES.items():
            values = training_frame[col].astype("string").str.strip().replace("", pd.NA).dropna()
            if (~values.isin(options)).any():
                raise ValueError(f"Unsupported training category in {col}.")
            modes[col] = str(values.mode().iloc[0]) if len(values) else options[0]
        self.state = {"reference_year": self.reference_year, "numeric_medians": medians.to_dict(), "categorical_modes": modes}
        raw, names = self._raw_features(training_frame)
        means = raw.mean(axis=0)
        stds = raw.std(axis=0, ddof=0)
        constant_mask = stds < 1e-12
        scales = np.where(constant_mask, 1.0, stds)
        self.state.update({"feature_names": names, "means": means.tolist(), "scales": scales.tolist(), "constant_features": [names[i] for i in np.where(constant_mask)[0]], "baselines": {k:v[0] for k,v in CATEGORIES.items()}, "fit_row_count": len(training_frame)})
        return self

    def transform(self, frame):
        raw, _ = self._raw_features(frame)
        scaled = (raw - np.asarray(self.state["means"])) / np.asarray(self.state["scales"])
        return np.column_stack([np.ones(len(frame)), scaled])

    def original_coefficients(self, theta):
        theta = np.asarray(theta, dtype=float)
        slopes = theta[1:] / np.asarray(self.state["scales"])
        intercept = theta[0] - np.asarray(self.state["means"]) @ slopes
        return np.r_[intercept, slopes]

    @classmethod
    def from_state(cls, state):
        obj = cls(state["reference_year"])
        obj.state = state
        return obj
