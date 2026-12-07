"""Safe JSON model loading, input validation, and additive explanations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import CATEGORIES, Preprocessor

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "model_bundle.json"
LABELS = {
    "intercept": "Baseline intercept", "age_years": "Age in the 2020 reference year",
    "distance_10k_km": "Distance driven", "fuel": "Fuel", "seller_type": "Seller type",
    "transmission": "Transmission", "owner": "Ownership history",
}


class PricePredictor:
    def __init__(self, bundle):
        if bundle.get("schema_version") != 1:
            raise ValueError("Unsupported model bundle schema; retrain with train.py.")
        self.bundle = bundle
        self.metadata = bundle["metadata"]
        self.preprocessor = Preprocessor.from_state(bundle["preprocessor"])

    def _model(self, method):
        if method not in ("normal_equation", "gradient_descent"):
            raise ValueError("Choose normal_equation or gradient_descent.")
        return self.bundle["models"][method]

    def coefficient_table(self, method="normal_equation"):
        model = self._model(method)
        names = ["intercept", *self.preprocessor.state["feature_names"]]
        rows = []
        for i, (feature, coefficient_lakh) in enumerate(zip(names, model["original_coefficients_lakh"])):
            coefficient = float(coefficient_lakh * 100000)
            if feature == "intercept":
                label, unit = LABELS[feature], "baseline price"
                explanation = "Predicted baseline for zero age and zero distance, Petrol, Individual, Manual, First Owner. This is an algebraic reference, not a typical car."
                baseline = None
            elif feature == "age_years":
                label, unit = f"Age at reference year {self.metadata['reference_year']}", "per year older"
                explanation = f"One extra year of age is associated with a change of INR {coefficient:,.0f}, holding the included features fixed."
                baseline = None
            elif feature == "distance_10k_km":
                label, unit = LABELS[feature], "per 10,000 km"
                explanation = f"An extra 10,000 km is associated with a change of INR {coefficient:,.0f}, holding the included features fixed."
                baseline = None
            else:
                field, level = feature.split("=", 1)
                baseline = CATEGORIES[field][0]
                label, unit = f"{LABELS[field]}: {level}", f"versus {baseline}"
                explanation = f"{level} is associated with INR {coefficient:,.0f} relative to {baseline}, with the included numeric and other category features fixed."
            rows.append({"feature": feature, "label": label, "coefficient_inr": coefficient,
                         "coefficient_lakh": float(coefficient_lakh),
                         "standardized_coefficient_lakh": float(model["standardized_coefficients_lakh"][i]),
                         "unit": unit, "baseline": baseline, "explanation": explanation + " This is a model association, not a causal effect."})
        return rows

    def predict(self, payload, method="normal_equation"):
        self._model(method)
        if not isinstance(payload, dict):
            raise ValueError("Supply the vehicle features as a JSON object.")
        inputs = {}
        required = {f["name"] for f in self.metadata["fields"]}
        missing = required - set(payload)
        if missing:
            raise ValueError("Missing inputs: " + ", ".join(sorted(missing)))
        unexpected = set(payload) - required
        if unexpected:
            raise ValueError("Unexpected inputs: " + ", ".join(sorted(unexpected)))
        for field in self.metadata["fields"]:
            key, value = field["name"], payload[field["name"]]
            if field["type"] == "select":
                if not isinstance(value, str) or value not in field["options"]:
                    raise ValueError(f"Choose a supported value for {field['label']}.")
                inputs[key] = value
            else:
                if isinstance(value, (bool, np.bool_)) or value is None:
                    raise ValueError(f"{field['label']} must be a finite number.")
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{field['label']} must be a finite number.") from None
                if not np.isfinite(value) or not field["min"] <= value <= field["max"]:
                    raise ValueError(f"{field['label']} must be between {field['min']} and {field['max']}.")
                if field["type"] == "integer" and value != int(value):
                    raise ValueError(f"{field['label']} must be a whole number.")
                inputs[key] = int(value) if field["type"] == "integer" else value
        model = self._model(method)
        X = self.preprocessor.transform(pd.DataFrame([inputs]))
        prediction_lakh = float((X @ np.asarray(model["standardized_coefficients_lakh"]))[0])
        coefficient_rows = self.coefficient_table(method)
        lookup = {r["feature"]: r for r in coefficient_rows}
        contributions = []
        values = {"intercept": 1.0, "age_years": self.metadata["reference_year"] - inputs["year"], "distance_10k_km": inputs["km_driven"] / 10000}
        for feature, value in values.items():
            row = dict(lookup[feature]);row.update({"value": float(value), "contribution_inr": float(value * row["coefficient_inr"])})
            contributions.append(row)
        for field, options in CATEGORIES.items():
            level = inputs[field]
            if level == options[0]:
                row = {"feature": field, "label": f"{LABELS[field]}: {level}", "value": 0.0, "unit": f"versus {options[0]}", "coefficient_inr": 0.0, "contribution_inr": 0.0, "explanation": f"{level} is the reference category, so its separate adjustment is zero. Its baseline effect is included in the intercept."}
            else:
                row = dict(lookup[f"{field}={level}"]);row.update({"value": 1.0, "contribution_inr": row["coefficient_inr"]})
            contributions.append(row)
        warnings = [self.metadata["historical_warning"]]
        for key in ["year", "km_driven"]:
            lo, hi = self.metadata["training_ranges"][key]
            if not lo <= inputs[key] <= hi:
                warnings.append(f"{key} is outside the training range ({lo:g} to {hi:g}); the estimate extrapolates.")
        for field in CATEGORIES:
            n = self.metadata["category_training_counts"][field].get(inputs[field], 0)
            if n < 30:
                warnings.append(f"Only {n} training listings use {field}={inputs[field]}; that adjustment has limited support.")
        if prediction_lakh < 0:
            warnings.append("The unconstrained linear model returned a negative price. This is an invalid practical estimate; it is shown without clipping to expose a model limitation.")
        return {"prediction_inr": prediction_lakh * 100000, "prediction_lakh": prediction_lakh,
                "method": method, "inputs": inputs, "contributions": contributions,
                "warnings": warnings, "reference_year": self.metadata["reference_year"]}


def load_predictor(path=None):
    path = DEFAULT_MODEL_PATH if path is None else Path(path)
    with path.open(encoding="utf-8") as handle:
        return PricePredictor(json.load(handle))
