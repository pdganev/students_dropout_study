"""Step 2 - Preprocessing, the time slices, and the leave-one-column-out scenarios.

What this script does
---------------------
1. Cleans the raw file: normalised column names and an integer target
   (0=Dropout, 1=Enrolled, 2=Graduate).
2. Makes ONE stratified 80/20 train/test split and saves the row indices.
   Cross-validation only ever sees the 80% part; the 20% holdout is used once,
   by the final models.
3. Defines the scenarios saved to ``artifacts/scenarios.json`` (+ a readable CSV):
   all 36 columns, the three time slices, then each column removed on its own.

Time slices use the column groups in ``src/config.py`` and the same encoding
rules as every other scenario. Nothing is re-tuned here.

- S0, at enrollment: demographic, socio-economic, macroeconomic, academic (24).
- S1, after semester 1: S0 plus the six first-semester columns (30).
- S2, after semester 2: all 36 columns. Same columns as the ``full`` scenario.

The transformers are NOT fitted here. :func:`build_preprocessor` builds them,
and they are fitted inside every CV fold, so validation rows never leak.

Encoding
--------
- Nominal columns, including ``Application mode``, are never passed through
  ``OrdinalEncoder``.
  Linear models (logistic regression, k-NN) get a one-hot encoding.
  Tree models get those columns as pandas categories, so the booster can
  split on the category itself. Decision trees and random forests in
  scikit-learn have no categorical split: they keep the original integer
  codes and split them as numbers.
- ``Application order`` is the only ordinal column. Every model gets
  ``OrdinalEncoder`` on the fixed scale 0 (first choice) through 9 (last).

Inputs : data.csv
Outputs: artifacts/clean.csv, artifacts/split.json,
         artifacts/scenarios.json, artifacts/scenarios.csv

Run    : python -m src.preprocess
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src import config as C

MODEL_FAMILY = {
    "LogisticRegression": "linear",
    "KNN": "linear",
    "DecisionTree": "tree",
    "RandomForest": "tree",
    "XGBoost": "tree",
    "LightGBM": "tree",
}

# ---------------------------------------------------------------------------
# Cleaning and split
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a model-ready frame: the 36 features and ``y``."""
    counts = df[C.TARGET].value_counts().to_dict()
    if counts != C.EXPECTED_CLASS_COUNTS:
        raise ValueError(f"Unexpected class counts {counts}")
    out = df[C.ALL_FEATURES].copy()
    out["y"] = df[C.TARGET].map(C.CLASS_TO_INT).astype(int)
    return out


def make_split(data: pd.DataFrame) -> dict:
    """Stratified 80/20 split; returns the row indices of both parts."""
    train_idx, test_idx = train_test_split(
        np.arange(len(data)), test_size=C.TEST_SIZE, stratify=data["y"], random_state=C.SEED
    )
    return {"train": sorted(int(i) for i in train_idx), "test": sorted(int(i) for i in test_idx)}


def load_clean() -> tuple[pd.DataFrame, dict]:
    """Load the cleaned data and the saved split (run this script first)."""
    data = pd.read_csv(C.ARTIFACTS / "clean.csv")
    split = json.loads((C.ARTIFACTS / "split.json").read_text())
    return data, split


# ---------------------------------------------------------------------------
# Preprocessors
# ---------------------------------------------------------------------------
def _column_roles(columns: list[str]) -> tuple[list[str], list[str], list[str]]:
    nominal = [c for c in columns if c in C.NOMINAL]
    ordinal = [c for c in columns if c in C.ORDINAL]
    other = [c for c in columns if c not in C.NOMINAL and c not in C.ORDINAL]
    return nominal, ordinal, other


def _ordinal_encoder(columns: list[str]) -> OrdinalEncoder:
    """Encode ordinal columns on their fixed rank scale, not as categories."""
    return OrdinalEncoder(
        categories=[C.ORDINAL_ORDER[col] for col in columns],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )


def build_preprocessor(columns: list[str], family: str, options: dict | None = None) -> ColumnTransformer:
    """Build an unfitted transformer for the given columns and model family.

    options:
        scale: True (default) or False - skip StandardScaler on the linear family.
    """
    options = options or {}
    if family not in ("linear", "tree"):
        raise ValueError(f"Unknown model family {family!r}")
    nominal, ordinal, other = _column_roles(columns)
    scale = family == "linear" and options.get("scale", True)
    transformers = []
    if family == "linear":
        if nominal:
            transformers.append((
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                nominal,
            ))
        if ordinal:
            ordinal_steps = [("encode", _ordinal_encoder(ordinal))]
            ordinal_steps.append(("scale", StandardScaler() if scale else "passthrough"))
            transformers.append(("ordinal", Pipeline(ordinal_steps), ordinal))
        if other:
            transformers.append(("other", StandardScaler() if scale else "passthrough", other))
    else:
        # Nominal columns stay as their original codes here. AsCategorical,
        # the next pipeline step, marks them as pandas categories. They are
        # not ordinal-encoded.
        if nominal:
            transformers.append(("nominal", "passthrough", nominal))
        if ordinal:
            transformers.append(("ordinal", _ordinal_encoder(ordinal), ordinal))
        if other:
            transformers.append(("other", "passthrough", other))
    if not transformers:
        raise ValueError("preprocessor got no columns")
    out = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    out.set_output(transform="pandas")
    return out


class AsCategorical(BaseEstimator, TransformerMixin):
    """Mark the nominal columns as pandas categories, without remapping their codes.

    Categories are learned on the training fold. A code that appears only in
    validation becomes missing, so the model does not see a level it was not
    trained on. ``Application order`` is not in this list; it is already an
    ordinal rank by the time this step runs.
    """

    def __init__(self, columns: list[str]):
        self.columns = columns

    def fit(self, X, y=None):
        frame = self._frame(X)
        self.categories_ = {}
        for col in self.columns:
            values = pd.to_numeric(frame[col], errors="raise")
            present = sorted(int(v) for v in pd.unique(values.dropna()))
            self.categories_[col] = present
        return self

    def transform(self, X):
        frame = self._frame(X)
        for col in self.columns:
            values = pd.to_numeric(frame[col], errors="raise").round().astype(int)
            frame[col] = pd.Categorical(values, categories=self.categories_[col])
        return frame

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        raise TypeError("AsCategorical expects the pandas frame produced by the preprocessor")


# ---------------------------------------------------------------------------
# Scenario catalogue
# ---------------------------------------------------------------------------
def _scenario(sid, stype, description, columns, reference=None):
    return {
        "id": sid,
        "type": stype,
        "description": description,
        "reference": reference,
        "removed": [],
        "options": {},
        "n_columns": len(columns),
        "columns": list(columns),
    }


def _time_slice_scenarios() -> list[dict]:
    """The three moments at which a column becomes known.

    Each later slice keeps every earlier column and adds the new semester.
    S2 is the full column list under a separate id so the time-slice tables
    can record precision and recall without mixing them into the ablation.
    """
    descriptions = {
        "S0": "At enrollment: demographic, socio-economic, macroeconomic and academic columns",
        "S1": "After semester 1: enrollment columns plus the six first-semester columns",
        "S2": "After semester 2: all 36 columns",
    }
    return [
        _scenario(sid, "time_slice", descriptions[sid], cols)
        for sid, cols in C.TIME_SLICES.items()
    ]


def build_scenarios() -> list[dict]:
    """All 36 columns, the three time slices, then each column removed on its own.

    ``full`` is the reference for the ablation. Each ``loco__<column>`` scenario
    is the full set without that one column. The drop is
    macro-F1(full) - macro-F1(loco).

    The time slices are not ablations. They answer a different question: what
    can the same models do with the columns known at enrollment, after
    semester 1, and after semester 2. S0 is a subset of S1, and S1 of S2.
    """
    full = C.ALL_FEATURES
    sc = [_scenario("full", "reference", "All 36 columns", full)]
    sc.extend(_time_slice_scenarios())
    for col in full:
        sc.append(_scenario(
            f"loco__{col}", "loco", f"All columns except '{col}'",
            [c for c in full if c != col], reference="full",
        ))
    s0, s1, s2 = (set(C.TIME_SLICES[s]) for s in ("S0", "S1", "S2"))
    if not (s0 < s1 < s2) or list(C.TIME_SLICES["S2"]) != list(full):
        raise ValueError("Time slices must be nested, and S2 must be every column")
    if len(s0) != 24 or len(s1) != 30 or len(s2) != 36:
        raise ValueError(f"Unexpected time-slice sizes: {len(s0)}, {len(s1)}, {len(s2)}")
    for s in sc:
        if s["reference"]:
            ref_cols = next(r["columns"] for r in sc if r["id"] == s["reference"])
            s["removed"] = [c for c in ref_cols if c not in s["columns"]]
    ids = [s["id"] for s in sc]
    assert len(ids) == len(set(ids)), "duplicate scenario ids"
    assert set(C.ORDINAL).isdisjoint(C.NOMINAL)
    return sc


def load_scenarios() -> list[dict]:
    """Read the scenario catalogue saved by this script."""
    return json.loads((C.ARTIFACTS / "scenarios.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    C.ensure_dirs()

    data = clean(C.load_raw())
    data.to_csv(C.ARTIFACTS / "clean.csv", index=False)

    split = make_split(data)
    (C.ARTIFACTS / "split.json").write_text(json.dumps(split))

    scenarios = build_scenarios()
    (C.ARTIFACTS / "scenarios.json").write_text(json.dumps(scenarios, indent=2, ensure_ascii=False), encoding="utf-8")
    table = pd.DataFrame(scenarios)
    table["removed"] = table["removed"].map(lambda cols: "; ".join(cols))
    table.drop(columns=["columns", "options"]).to_csv(C.ARTIFACTS / "scenarios.csv", index=False)

    y = data["y"].to_numpy()
    for part in ["train", "test"]:
        counts = np.bincount(y[split[part]], minlength=3)
        print(f"{part:5s}: {len(split[part])} rows  " +
              "  ".join(f"{name}={n}" for name, n in zip(C.CLASS_ORDER, counts)))
    n_time = sum(s["type"] == "time_slice" for s in scenarios)
    n_loco = sum(s["type"] == "loco" for s in scenarios)
    print(f"{len(scenarios)} scenarios (1 reference + {n_time} time slices + {n_loco} leave-one-column-out)")
    for s in scenarios:
        if s["type"] == "time_slice":
            print(f"  {s['id']}: {s['n_columns']} columns - {s['description']}")
    print("Nominal, one-hot for linear / categorical for trees:")
    for col in C.NOMINAL:
        print(f"  {col}")
    print("OrdinalEncoder: " + ", ".join(C.ORDINAL))


if __name__ == "__main__":
    main()
