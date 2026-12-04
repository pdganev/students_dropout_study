"""Playground experiment: does the number of unfinished units predict dropout?

unfinished = enrolled - credited - approved, per semester. Single-feature
decision trees (delta_1 only for semester 1, delta_2 only for semester 2) are
scored with the project protocol: seed 42, RepeatedStratifiedKFold 5 x 3,
min_samples_leaf=20, balanced vs unweighted class weights.

Sections
--------
1. Column checks: how enrolled, credited, approved, evaluations and
   without_evaluations relate, to see whether the delta formula is sound.
2. Who gets a negative or zero delta (including students with 0 enrolled units).
3. Outcome shares at each exact value and above each cut.
4. CV trees on the 3-class target, with every metric, per depth and weighting.
5. Variants for this experiment only: drop negative deltas, alternative delta
   definitions, and a binary Dropout-vs-rest target.

Not part of the official pipeline (src/, results/).

Run    : python experiments/unfinished_units.py
         python experiments/unfinished_units.py --save    # also write CSVs to experiments/out/
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "out"
SEED = 42
LABELS = ["Dropout", "Enrolled", "Graduate"]
DEPTHS = [1, 2, 3, 4, 6, None]
WEIGHTS = [("unweighted", None), ("balanced", "balanced")]
SEMS = {"1": "1st", "2": "2nd"}


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data.csv", sep=";")
    df.columns = [
        c.strip().lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        for c in df.columns
    ]
    for k, s in SEMS.items():
        p = f"curricular_units_{s}_sem_"
        df[f"enrolled_{k}"] = df[p + "enrolled"]
        df[f"credited_{k}"] = df[p + "credited"]
        df[f"approved_{k}"] = df[p + "approved"]
        df[f"evaluations_{k}"] = df[p + "evaluations"]
        df[f"no_eval_{k}"] = df[p + "without_evaluations"]
        df[f"delta_{k}"] = df[f"enrolled_{k}"] - df[f"credited_{k}"] - df[f"approved_{k}"]
        df[f"failed_{k}"] = df[f"enrolled_{k}"] - df[f"approved_{k}"]
    return df


def header(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def shares(frame: pd.DataFrame) -> pd.Series:
    out = frame["target"].value_counts(normalize=True).reindex(LABELS, fill_value=0).round(3)
    out["n"] = len(frame)
    return out


# ---------------------------------------------------------------------------
# 1. Column checks
# ---------------------------------------------------------------------------
def column_checks(df: pd.DataFrame) -> pd.DataFrame:
    header("1. How enrolled, credited and approved relate")
    rows = []
    for k in SEMS:
        e, c, a = df[f"enrolled_{k}"], df[f"credited_{k}"], df[f"approved_{k}"]
        has_credit = c > 0
        rows.append({
            "semester": k,
            "students": len(df),
            "credited > 0": int(has_credit.sum()),
            "approved > enrolled": int((a > e).sum()),
            "credited > enrolled": int((c > e).sum()),
            "credited > approved (among credited>0)": int((c > a)[has_credit].sum()),
            "approved >= credited (among credited>0)": int((a >= c)[has_credit].sum()),
            "enrolled == 0": int((e == 0).sum()),
            "enrolled == 0 and credited > 0": int(((e == 0) & has_credit).sum()),
            "delta < 0": int((df[f"delta_{k}"] < 0).sum()),
            "enrolled - approved < 0": int((df[f"failed_{k}"] < 0).sum()),
            "evaluations < approved": int((df[f"evaluations_{k}"] < a).sum()),
        })
    table = pd.DataFrame(rows).set_index("semester").T
    print(table.to_string())

    for k in SEMS:
        credited = df[df[f"credited_{k}"] > 0]
        print(f"\nSemester {k}, students with credited units (first 12 rows):")
        cols = [f"enrolled_{k}", f"credited_{k}", f"approved_{k}", f"evaluations_{k}",
                f"no_eval_{k}", f"delta_{k}", f"failed_{k}", "target"]
        print(credited[cols].head(12).to_string(index=False))
        ratio = (credited[f"approved_{k}"] - credited[f"credited_{k}"]).describe().round(2)
        print(f"approved - credited among them: {ratio.to_dict()}")
    return table


# ---------------------------------------------------------------------------
# 2. Negative and zero deltas
# ---------------------------------------------------------------------------
def sign_groups(df: pd.DataFrame) -> pd.DataFrame:
    header("2. Who has a negative or zero delta")
    rows = []
    for k in SEMS:
        d, e = df[f"delta_{k}"], df[f"enrolled_{k}"]
        groups = {
            "delta < 0": d < 0,
            "delta == 0, enrolled > 0": (d == 0) & (e > 0),
            "delta == 0, enrolled == 0": (d == 0) & (e == 0),
            "enrolled == 0 (any delta)": e == 0,
            "delta > 0": d > 0,
            "all": pd.Series(True, index=df.index),
        }
        for name, mask in groups.items():
            rows.append({"semester": k, "group": name, **shares(df[mask]).to_dict()})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    for k in SEMS:
        neg = df[df[f"delta_{k}"] < 0]
        print(f"\nSemester {k}, negative delta: credited units and delta")
        print(neg[f"credited_{k}"].describe().round(2).to_dict())
        print(neg[f"delta_{k}"].value_counts().sort_index().to_dict())
    return table


# ---------------------------------------------------------------------------
# 3. Outcome shares by value and above a cut
# ---------------------------------------------------------------------------
def outcome_tables(df: pd.DataFrame, col_prefix: str = "delta") -> tuple[pd.DataFrame, pd.DataFrame]:
    header(f"3. Outcome shares by {col_prefix} value and above each cut")
    exact_rows, above_rows = [], []
    for k in SEMS:
        d = df[f"{col_prefix}_{k}"]
        n_drop = int((df["target"] == "Dropout").sum())
        for v in range(-3, 9):
            exact_rows.append({"semester": k, "value": v, **shares(df[d == v]).to_dict()})
        for cut in range(0, 8):
            sel = df[d > cut]
            caught = int((sel["target"] == "Dropout").sum())
            above_rows.append({
                "semester": k, "above": cut, **shares(sel).to_dict(),
                "dropout_recall": round(caught / n_drop, 3),
            })
    exact, above = pd.DataFrame(exact_rows), pd.DataFrame(above_rows)
    print(exact.to_string(index=False))
    print()
    print(above.to_string(index=False))
    return exact, above


# ---------------------------------------------------------------------------
# 4. CV trees
# ---------------------------------------------------------------------------
def fold_metrics(y_true, y_pred, proba, classes, labels) -> dict:
    aligned = np.zeros((len(y_true), len(labels)))
    for i, name in enumerate(classes):
        aligned[:, labels.index(name)] = proba[:, i]
    aligned = np.clip(aligned, 1e-15, None)
    aligned /= aligned.sum(axis=1, keepdims=True)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "log_loss": log_loss(y_true, aligned, labels=labels),
    }
    p = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    r = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for name, pi, ri, fi in zip(labels, p, r, f):
        out[f"precision_{name}"] = pi
        out[f"recall_{name}"] = ri
        out[f"f1_{name}"] = fi
    return out


def cv_trees(df: pd.DataFrame, feature_prefix: str, target: pd.Series, labels: list[str],
             tag: str) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    y = target.to_numpy()
    rows = []
    for k in SEMS:
        X = df[[f"{feature_prefix}_{k}"]].to_numpy()
        for weight_name, weight in WEIGHTS:
            for depth in DEPTHS:
                folds, cuts = [], []
                for train, test in cv.split(X, y):
                    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20,
                                                 class_weight=weight, random_state=SEED)
                    clf.fit(X[train], y[train])
                    folds.append(fold_metrics(y[test], clf.predict(X[test]),
                                              clf.predict_proba(X[test]), clf.classes_, labels))
                    if depth == 1:
                        cuts.append(clf.tree_.threshold[0])
                row = {"variant": tag, "semester": k, "weighting": weight_name,
                       "depth": "none" if depth is None else depth,
                       **pd.DataFrame(folds).mean().round(3).to_dict()}
                if cuts:
                    row["depth1_cuts"] = sorted({float(c) for c in cuts})
                rows.append(row)
    return pd.DataFrame(rows)


def print_scores(scores: pd.DataFrame, title: str) -> None:
    header(title)
    cols = ["semester", "weighting", "depth", "accuracy", "balanced_accuracy", "macro_f1",
            "weighted_f1", "log_loss", "precision_Dropout", "recall_Dropout", "f1_Dropout"]
    extra = [c for c in scores.columns if c.startswith(("f1_Enrolled", "f1_Graduate", "f1_Rest"))]
    cuts = ["depth1_cuts"] if "depth1_cuts" in scores.columns else []
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(scores[cols + extra + cuts].to_string(index=False))


# ---------------------------------------------------------------------------
# 5. Variants
# ---------------------------------------------------------------------------
def variants(df: pd.DataFrame) -> list[pd.DataFrame]:
    results = []

    base = cv_trees(df, "delta", df["target"], LABELS, "delta, all students")
    print_scores(base, "4. CV trees, delta, 3 classes, all students")
    results.append(base)

    for k in SEMS:
        kept = df[df[f"delta_{k}"] >= 0]
        sub = cv_trees(kept.assign(**{f"delta_{j}": kept[f"delta_{k}"] for j in SEMS}),
                       "delta", kept["target"], LABELS, f"delta, negatives dropped (sem {k})")
        sub = sub[sub["semester"] == k]
        results.append(sub)
    print_scores(pd.concat(results[1:]), "5a. Negatives dropped (each semester filtered on its own delta)")

    alt = cv_trees(df, "failed", df["target"], LABELS, "enrolled - approved")
    print_scores(alt, "5b. Alternative feature: enrolled - approved (credited not subtracted)")
    results.append(alt)

    binary = df["target"].where(df["target"] == "Dropout", "Rest")
    bin_scores = cv_trees(df, "delta", binary, ["Dropout", "Rest"], "delta, Dropout vs Rest")
    print_scores(bin_scores, "5c. Binary target: Dropout vs Rest")
    results.append(bin_scores)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", action="store_true", help="write tables to experiments/out/")
    args = parser.parse_args()

    df = load()
    checks = column_checks(df)
    signs = sign_groups(df)
    exact, above = outcome_tables(df, "delta")
    exact_alt, above_alt = outcome_tables(df, "failed")
    scores = pd.concat(variants(df), ignore_index=True)

    if args.save:
        OUT.mkdir(exist_ok=True)
        checks.to_csv(OUT / "column_checks.csv")
        signs.to_csv(OUT / "sign_groups.csv", index=False)
        exact.to_csv(OUT / "delta_exact.csv", index=False)
        above.to_csv(OUT / "delta_above.csv", index=False)
        exact_alt.to_csv(OUT / "failed_exact.csv", index=False)
        above_alt.to_csv(OUT / "failed_above.csv", index=False)
        scores.to_csv(OUT / "tree_scores.csv", index=False)
        print(f"\nSaved tables to {OUT}")


if __name__ == "__main__":
    main()
