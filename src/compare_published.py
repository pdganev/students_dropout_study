"""Compare our models with the two published experiments, and run the ones we skipped.

What the papers actually did
----------------------------
Realinho et al. (2022), Data 7(11), 146
    No accuracy table. They rank features with permutation importance (F1)
    on Random Forest, XGBoost, LightGBM and CatBoost, using the public file.
    Five features are important in all four models: 2nd-semester approved units,
    1st-semester approved units, 2nd-semester grade, Course, and tuition fees.

Martins et al. (2023), Applied Sciences 13(8), 4702
    Three time slices. Models: SMOTE + Random Forest (their reference),
    SVMSMOTE + Random Forest, Balanced Random Forest, Easy Ensemble, RUSBoost.
    Protocol: a stratified 90/10 split, repeated 10 times with different seeds.
    SMOTE is fit on the training part only. They report the mean and the
    standard deviation of the "global F1" and of balanced accuracy over the
    10 test sets. The paper prints the binary F1 formula and never says
    whether the multiclass score is the macro average or the weighted average,
    so this script reports both.
    Their file is NOT the public one: 4433 students from 2009/10 to 2017/18.
    At slice S2 they delete students who had already left, leaving only 398
    dropouts. This script uses the public file and keeps every student, so the
    S2 run is a different experiment. That limitation is printed, not hidden.

Inputs : artifacts/clean.csv, artifacts/perm_importance.csv, artifacts/oof_predictions.csv
Outputs: results/tables/16_martins2023_protocol.csv
         results/tables/17_martins2023_gini_top.csv
         results/tables/18_realinho2022_permutation_ranks.csv
         results/tables/19_our_oof_macro_vs_weighted.csv

Run    : python -m src.compare_published
"""

import argparse

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src import config as C
from src.preprocess import build_preprocessor, load_clean

N_REPEATS = 10
N_ESTIMATORS = 300
PUBLISHED_BEST_F1 = {"S0": 0.650, "S1": 0.745, "S2": 0.741}  # best model per slice, Martins et al. 2023

# The five features Realinho et al. (2022) found important in every algorithm.
REALINHO_FIVE = [
    "Curricular units 2nd sem (approved)",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Course",
    "Tuition fees up to date",
]


def _metrics(y_true, y_pred) -> dict:
    per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=[0, 1, 2], zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        **{f"f1_{c}": v for c, v in zip(C.CLASS_ORDER, per_class)},
    }


def _fit_predict(model_name, X_train, y_train, X_test, seed):
    """Fit one Martins-style model. SMOTE sees only the training rows."""
    if model_name == "SMOTE+RF":
        # SMOTE needs at least k+1 rows of each class. The smallest class in a
        # 90% draw still has about 700 rows, so k=5 is safe.
        X_bal, y_bal = SMOTE(random_state=seed).fit_resample(X_train, y_train)
        clf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS, max_features="sqrt", random_state=seed, n_jobs=-1
        )
        clf.fit(X_bal, y_bal)
    elif model_name == "BalancedRF":
        clf = BalancedRandomForestClassifier(
            n_estimators=N_ESTIMATORS, sampling_strategy="all", replacement=True,
            random_state=seed, n_jobs=-1,
        )
        clf.fit(X_train, y_train)
    elif model_name == "RF class_weight":
        clf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS, class_weight="balanced_subsample",
            max_features="sqrt", random_state=seed, n_jobs=-1,
        )
        clf.fit(X_train, y_train)
    else:
        raise ValueError(model_name)
    return clf, clf.predict(X_test), clf.predict(X_train)


def martins_protocol(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """10 random 90/10 splits, three slices, three models. Returns fold rows and a summary."""
    y = data["y"].to_numpy()
    rows = []
    models = ["SMOTE+RF", "BalancedRF", "RF class_weight"]
    for slice_name, columns in C.TIME_SLICES.items():
        frame = data[columns]
        for seed in range(C.SEED, C.SEED + N_REPEATS):
            tr, te = train_test_split(np.arange(len(data)), test_size=0.10, stratify=y, random_state=seed)
            prep = build_preprocessor(columns, "tree")
            X_tr = prep.fit_transform(frame.iloc[tr])
            X_te = prep.transform(frame.iloc[te])
            for model_name in models:
                _, pred_te, pred_tr = _fit_predict(model_name, X_tr, y[tr], X_te, seed)
                rec = {"slice": slice_name, "model": model_name, "seed": seed, "part": "test"}
                rec.update(_metrics(y[te], pred_te))
                rows.append(rec)
                rec_tr = {"slice": slice_name, "model": model_name, "seed": seed, "part": "train_original"}
                rec_tr.update(_metrics(y[tr], pred_tr))
                rows.append(rec_tr)
            print(f"  {slice_name} seed {seed} done", flush=True)
    detail = pd.DataFrame(rows)
    test = detail[detail["part"] == "test"]
    summary = (
        test.groupby(["slice", "model"])
        [["macro_f1", "weighted_f1", "balanced_accuracy", "f1_Dropout", "f1_Enrolled", "f1_Graduate"]]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary["published_best_f1"] = summary["slice"].map(PUBLISHED_BEST_F1)
    return detail, summary


def gini_top(data: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    """Gini importance of SMOTE+RF and BalancedRF, the measure Martins et al. plot."""
    y = data["y"].to_numpy()
    tr, _ = train_test_split(np.arange(len(data)), test_size=0.10, stratify=y, random_state=C.SEED)
    rows = []
    for slice_name, columns in C.TIME_SLICES.items():
        prep = build_preprocessor(columns, "tree")
        X_tr = prep.fit_transform(data[columns].iloc[tr])
        names = list(prep.get_feature_names_out())
        for model_name in ["SMOTE+RF", "BalancedRF"]:
            clf, _, _ = _fit_predict(model_name, X_tr, y[tr], X_tr[:2], C.SEED)
            order = np.argsort(clf.feature_importances_)[::-1][:k]
            for rank, j in enumerate(order, start=1):
                rows.append({
                    "slice": slice_name, "model": model_name, "rank": rank,
                    "column": names[j], "gini_importance": clf.feature_importances_[j],
                })
    return pd.DataFrame(rows)


def realinho_ranks() -> pd.DataFrame:
    """Where Realinho's five features sit in our permutation ranking."""
    perm = pd.read_csv(C.ARTIFACTS / "perm_importance.csv")
    rows = []
    for model, g in perm.groupby("model"):
        g = g.sort_values("importance_mean", ascending=False).reset_index(drop=True)
        for feature in REALINHO_FIVE:
            hit = g.index[g["column"] == feature]
            rank = int(hit[0]) + 1 if len(hit) else None
            rows.append({
                "model": model, "column": feature, "rank": rank, "n_columns": len(g),
                "importance_mean": float(g.loc[hit[0], "importance_mean"]) if len(hit) else None,
                "in_top_10": rank is not None and rank <= 10,
            })
    return pd.DataFrame(rows)


def our_oof_scores() -> pd.DataFrame:
    """Macro vs weighted F1 of our own out-of-fold predictions, same predictions, two averages."""
    oof = pd.read_csv(C.ARTIFACTS / "oof_predictions.csv")
    proba = [f"p_{c}" for c in C.CLASS_ORDER]
    rows = []
    for (model, scenario), g in oof.groupby(["model", "scenario"]):
        pred = g[proba].to_numpy().argmax(axis=1)
        m = _metrics(g["y_true"].to_numpy(), pred)
        rows.append({"model": model, "scenario": scenario, **m})
    return pd.DataFrame(rows).sort_values(["scenario", "macro_f1"], ascending=[True, False])


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    C.ensure_dirs()
    data, _ = load_clean()

    print("Martins et al. 2023 protocol on the PUBLIC file (10 x 90/10, all students kept)")
    detail, summary = martins_protocol(data)
    detail.to_csv(C.RESULTS_TABLES / "16_martins2023_protocol_runs.csv", index=False, float_format="%.4f")
    summary.to_csv(C.RESULTS_TABLES / "16_martins2023_protocol.csv", index=False, float_format="%.4f")
    print(summary.to_string(index=False))

    print("Gini importance (what Martins et al. plot)")
    top = gini_top(data)
    top.to_csv(C.RESULTS_TABLES / "17_martins2023_gini_top.csv", index=False, float_format="%.4f")

    print("Realinho et al. 2022: rank of their five features in our permutation importance")
    ranks = realinho_ranks()
    ranks.to_csv(C.RESULTS_TABLES / "18_realinho2022_permutation_ranks.csv", index=False, float_format="%.4f")
    print(ranks.to_string(index=False))

    print("Our models, macro-F1 vs weighted-F1, from the saved out-of-fold predictions")
    ours = our_oof_scores()
    ours.to_csv(C.RESULTS_TABLES / "19_our_oof_macro_vs_weighted.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
