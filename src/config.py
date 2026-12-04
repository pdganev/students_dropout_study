"""Shared configuration for the whole pipeline.

Every script imports its paths, column definitions and random seed from here,
so a change made in this file applies consistently to EDA, preprocessing,
training and evaluation.
"""

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data.csv"

EDA_DIR = ROOT / "eda"
EDA_TABLES = EDA_DIR / "tables"
EDA_PLOTS = EDA_DIR / "plots"

ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"

RESULTS_DIR = ROOT / "results"
RESULTS_TABLES = RESULTS_DIR / "tables"
RESULTS_PLOTS = RESULTS_DIR / "plots"

# ---------------------------------------------------------------------------
# Reproducibility and evaluation protocol
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20          # stratified holdout, touched only by the final models
CV_FOLDS = 5              # stratified K-fold on the training part
CV_REPEATS = 3            # repeated with different shuffles -> 15 paired folds
QUICK_FOLDS = 3           # used by --quick smoke runs
QUICK_REPEATS = 1

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET = "Target"
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
CLASS_TO_INT = {name: i for i, name in enumerate(CLASS_ORDER)}
CLASS_COLOR = {"Dropout": "#D55E00", "Enrolled": "#0072B2", "Graduate": "#009E73"}
EXPECTED_CLASS_COUNTS = {"Dropout": 1421, "Enrolled": 794, "Graduate": 2209}

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
# Course codes in the public CSV (not renumbered like the paper's appendix).
COURSE_NAME = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}

# Integer codes in the file. EDA still treats every one of these as a category.
# Modeling (see src/preprocess.py):
#   NOMINAL - unordered, including Application mode. Never OrdinalEncoder.
#             One-hot for linear models, pandas category for tree models.
#   ORDINAL - Application order only. 0 is the first choice and 9 the last.
CODE_COLUMNS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]
ORDINAL = ["Application order"]
# Fixed scale so a missing code in one fold does not renumber the others.
ORDINAL_ORDER = {"Application order": list(range(10))}
NOMINAL = list(CODE_COLUMNS)

BINARY = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

SEM1 = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]
SEM2 = [c.replace("1st", "2nd") for c in SEM1]

# Columns grouped by meaning. The group also tells *when* the university knows them.
FEATURE_GROUPS = {
    "Demographic": [
        "Marital status", "Nacionality", "Displaced", "Gender",
        "Age at enrollment", "International",
    ],
    "Socio-economic": [
        "Mother's qualification", "Father's qualification",
        "Mother's occupation", "Father's occupation",
        "Educational special needs", "Debtor",
        "Tuition fees up to date", "Scholarship holder",
    ],
    "Macroeconomic": ["Unemployment rate", "Inflation rate", "GDP"],
    "Academic at enrollment": [
        "Application mode", "Application order", "Course",
        "Daytime/evening attendance", "Previous qualification",
        "Previous qualification (grade)", "Admission grade",
    ],
    "Semester 1": SEM1,
    "Semester 2": SEM2,
}
GROUP_OF = {col: group for group, cols in FEATURE_GROUPS.items() for col in cols}
ALL_FEATURES = [col for cols in FEATURE_GROUPS.values() for col in cols]
NUMERIC = [c for c in ALL_FEATURES if c not in CODE_COLUMNS and c not in BINARY and c not in ORDINAL]

S0_GROUPS = ["Demographic", "Socio-economic", "Macroeconomic", "Academic at enrollment"]
TIME_SLICES = {
    "S0": [c for g in S0_GROUPS for c in FEATURE_GROUPS[g]],                  # at enrollment
    "S1": [c for g in S0_GROUPS + ["Semester 1"] for c in FEATURE_GROUPS[g]],  # end of semester 1
    "S2": ALL_FEATURES,                                                        # end of semester 2
}
TIME_SLICE_LABEL = {
    "S0": "S0: at enrollment",
    "S1": "S1: end of 1st semester",
    "S2": "S2: end of 2nd semester",
}

# Short labels used on plot axes.
SHORT_NAME = {
    "Curricular units 1st sem (credited)": "Sem1 credited",
    "Curricular units 1st sem (enrolled)": "Sem1 enrolled",
    "Curricular units 1st sem (evaluations)": "Sem1 evaluations",
    "Curricular units 1st sem (approved)": "Sem1 approved",
    "Curricular units 1st sem (grade)": "Sem1 grade",
    "Curricular units 1st sem (without evaluations)": "Sem1 without eval.",
    "Curricular units 2nd sem (credited)": "Sem2 credited",
    "Curricular units 2nd sem (enrolled)": "Sem2 enrolled",
    "Curricular units 2nd sem (evaluations)": "Sem2 evaluations",
    "Curricular units 2nd sem (approved)": "Sem2 approved",
    "Curricular units 2nd sem (grade)": "Sem2 grade",
    "Curricular units 2nd sem (without evaluations)": "Sem2 without eval.",
    "Previous qualification (grade)": "Prev. qualification grade",
    "Daytime/evening attendance": "Daytime attendance",
}


def short(col: str) -> str:
    """Return a compact column label for plots."""
    return SHORT_NAME.get(col, col)


def load_raw() -> pd.DataFrame:
    """Read data.csv and normalise column names.

    The original header contains stray whitespace, e.g. "Daytime/evening attendance\\t",
    which would otherwise break look-ups by name.
    """
    df = pd.read_csv(DATA_PATH, sep=";")
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    missing = set(ALL_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"data.csv is missing expected columns: {sorted(missing)}")
    return df


def ensure_dirs() -> None:
    """Create every output folder used by the pipeline."""
    for path in [EDA_TABLES, EDA_PLOTS, ARTIFACTS, MODELS_DIR, RESULTS_TABLES, RESULTS_PLOTS]:
        path.mkdir(parents=True, exist_ok=True)
