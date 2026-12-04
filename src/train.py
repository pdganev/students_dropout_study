"""Step 3 - Train the six models, the time slices, and the leave-one-column-out ablation.

Protocol
--------
1. Hyper-parameter tuning: a small RandomizedSearchCV per model, on the
   training part only and on all 36 columns (scenario ``full``). The best
   parameters are then FROZEN for every other scenario, so a change in score
   comes from the columns, not from re-tuning.
2. Cross-validation: every (model, scenario) pair is scored on exactly the
   same RepeatedStratifiedKFold folds (5 folds x 3 repeats = 15 folds).
   Identical folds make "full minus scenario" and "later slice minus earlier
   slice" paired comparisons.
3. Final models: each model is refitted on the whole training part with all
   36 columns and evaluated ONCE on the untouched 20% holdout.
4. Time slices: the same frozen models are refitted on the columns known at
   enrollment (S0), after semester 1 (S1) and after semester 2 (S2), scored
   on the same 15 folds, then refitted once more and scored on the holdout.
   Precision and recall are recorded for every class. The holdout is not used
   to choose a model or a slice.

There is no dummy baseline. The models are logistic regression, k-NN,
a decision tree, a random forest, XGBoost and LightGBM.

Class imbalance is handled by class weights ("balanced") in every model that
supports it. XGBoost receives balanced sample weights. k-NN has no weighting
option and is left unweighted.

Inputs : artifacts/clean.csv, split.json, scenarios.json  (from src.preprocess)
Outputs: artifacts/best_params.json   tuned hyper-parameters
         artifacts/cv_scores.csv      one row per model x scenario x fold
         artifacts/holdout_preds.csv  holdout predictions of the final models (all 36 columns)
         artifacts/time_slice_holdout_preds.csv
                                  holdout predictions at S0, S1 and S2
         artifacts/models/*.joblib    final fitted pipelines
         artifacts/run_info.json      settings and library versions

Run    : python -m src.train
         python -m src.train --quick
         python -m src.train --models XGBoost,LightGBM
Results are cached per (model, scenario); an interrupted run resumes where it stopped.
"""

import argparse
import hashlib
import json
import platform
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

import lightgbm
import xgboost
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src import config as C
from src.preprocess import MODEL_FAMILY, AsCategorical, build_preprocessor, load_clean, load_scenarios

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

MODELS = ["LogisticRegression", "KNN", "DecisionTree", "RandomForest", "XGBoost", "LightGBM"]
FULL_ID = "full"
N_TUNING_ITER = 25


def make_estimator(name: str, params: dict | None = None):
    """Return an unfitted classifier with sensible defaults, overridden by ``params``."""
    params = params or {}
    if name == "LogisticRegression":
        est = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
    elif name == "KNN":
        est = KNeighborsClassifier(n_neighbors=25, weights="distance")
    elif name == "DecisionTree":
        est = DecisionTreeClassifier(class_weight="balanced", max_depth=6, min_samples_leaf=20,
                                     random_state=C.SEED)
    elif name == "RandomForest":
        est = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     min_samples_leaf=2, random_state=C.SEED, n_jobs=1)
    elif name == "XGBoost":
        est = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
                            colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
                            eval_metric="mlogloss", random_state=C.SEED, n_jobs=1, verbosity=0)
    elif name == "LightGBM":
        est = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.9,
                             subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                             random_state=C.SEED, n_jobs=1, verbose=-1)
    else:
        raise ValueError(name)
    return est.set_params(**params)


SEARCH_SPACE = {
    "LogisticRegression": {"C": loguniform(1e-2, 1e1)},
    "KNN": {"n_neighbors": randint(5, 80), "weights": ["uniform", "distance"], "p": [1, 2]},
    "DecisionTree": {"max_depth": randint(3, 13), "min_samples_leaf": randint(1, 60),
                     "criterion": ["gini", "entropy"]},
    "RandomForest": {"max_depth": [None, 8, 12, 20], "min_samples_leaf": randint(1, 12),
                     "max_features": ["sqrt", 0.3, 0.5]},
    "XGBoost": {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.02, 0.2),
                "max_depth": randint(2, 7), "subsample": uniform(0.7, 0.3),
                "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 10),
                "reg_lambda": loguniform(0.1, 10)},
    "LightGBM": {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.02, 0.2),
                 "num_leaves": randint(7, 64), "min_child_samples": randint(10, 60),
                 "subsample": uniform(0.7, 0.3), "colsample_bytree": uniform(0.5, 0.5),
                 "reg_lambda": loguniform(0.1, 10)},
}


def make_pipeline(model: str, scenario: dict, params: dict | None) -> Pipeline:
    """Preprocessor (fitted inside each fold) + classifier."""
    family = MODEL_FAMILY[model]
    prep = build_preprocessor(scenario["columns"], family, scenario.get("options"))
    steps = [("prep", prep)]
    if family == "tree":
        nominal = [c for c in scenario["columns"] if c in C.NOMINAL]
        steps.append(("categorical", AsCategorical(nominal)))
    steps.append(("model", make_estimator(model, params)))
    return Pipeline(steps)


def _fit_params(model: str, pipe: Pipeline, y: np.ndarray) -> dict:
    """Extra arguments for Pipeline.fit.

    LightGBM is told which columns are categories. XGBoost sees the same
    pandas category dtype because ``enable_categorical`` is set on the estimator.
    """
    params = {}
    if model == "XGBoost":
        params["model__sample_weight"] = compute_sample_weight("balanced", y)
    if model == "LightGBM":
        nominal = list(pipe.named_steps["categorical"].columns)
        if nominal:
            params["model__categorical_feature"] = nominal
    return params


def fit_pipeline(pipe: Pipeline, model: str, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """Fit one pipeline. XGBoost has no class_weight, so it gets sample weights."""
    pipe.fit(X, y, **_fit_params(model, pipe, y))
    return pipe


def score(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Class metrics from predicted probabilities.

    The predicted label is the class with the highest probability. Precision,
    recall and F1 are computed per class (Dropout, Enrolled, Graduate).
    ``macro_precision``, ``macro_recall`` and ``macro_f1`` are the unweighted
    means of those three class-wise scores. Macro-F1 is the mean of the F1
    scores, not the harmonic mean of macro-precision and macro-recall.
    For this single-label rule, macro-recall equals balanced accuracy.
    """
    pred = proba.argmax(axis=1)
    labels = [0, 1, 2]
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, pred, average=None, labels=labels, zero_division=0
    )
    per_class_f1 = f1_score(y_true, pred, average=None, labels=labels, zero_division=0)
    return {
        "macro_f1": f1_score(y_true, pred, average="macro", labels=labels, zero_division=0),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-15, 1), labels=labels),
        **{f"precision_{c}": float(v) for c, v in zip(C.CLASS_ORDER, precision)},
        **{f"recall_{c}": float(v) for c, v in zip(C.CLASS_ORDER, recall)},
        **{f"f1_{c}": float(v) for c, v in zip(C.CLASS_ORDER, per_class_f1)},
    }


def tune(models, X, y, scenarios, n_jobs, quick) -> dict:
    """RandomizedSearchCV on all 36 columns (training part only)."""
    path = C.ARTIFACTS / "best_params.json"
    if quick:
        print("Quick mode: skipping tuning, using default hyper-parameters.")
        return {m: {} for m in models}
    best = json.loads(path.read_text()) if path.exists() else {}
    full = next(s for s in scenarios if s["id"] == FULL_ID)
    for model in models:
        if model in best:
            continue
        start = time.time()
        search = RandomizedSearchCV(
            make_pipeline(model, full, None),
            {f"model__{k}": v for k, v in SEARCH_SPACE[model].items()},
            n_iter=N_TUNING_ITER, scoring="f1_macro", n_jobs=n_jobs, random_state=C.SEED,
            cv=StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED + 1),
        )
        search.fit(X, y, **_fit_params(model, search.estimator, y))
        params = {k.removeprefix("model__"): (v.item() if hasattr(v, "item") else v)
                  for k, v in search.best_params_.items()}
        best[model] = {"params": params, "tuning_cv_macro_f1": float(search.best_score_)}
        path.write_text(json.dumps(best, indent=2))
        print(f"  tuned {model:18s} macro-F1={search.best_score_:.4f} in {time.time() - start:.0f}s  {params}")
    return {m: best[m]["params"] for m in models if m in best}


def _cv_task(model, scenario, params, X, y, fold_id, repeat, train_idx, val_idx):
    """Fit one model on one fold and return its metrics."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    pipe = fit_pipeline(make_pipeline(model, scenario, params), model, X.iloc[train_idx], y[train_idx])
    proba = pipe.predict_proba(X.iloc[val_idx])
    return {
        "model": model, "scenario": scenario["id"], "scenario_type": scenario["type"],
        "fold": fold_id, "repeat": repeat, **score(y[val_idx], proba),
        "train_macro_f1": f1_score(y[train_idx], pipe.predict(X.iloc[train_idx]), average="macro"),
    }


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_+.-]+", "_", name)


def run_cv(models, scenarios, params, X, y, folds, cache_dir, n_jobs):
    """Score every (model, scenario) on the shared folds, with caching."""
    for model in models:
        todo = [s for s in scenarios if not (cache_dir / model / f"{_safe(s['id'])}.csv").exists()]
        if not todo:
            print(f"  {model:18s} all scenarios cached")
            continue
        start = time.time()
        tasks = [
            delayed(_cv_task)(model, s, params.get(model, {}), X, y, f, rep, tr, va)
            for s in todo for f, (rep, tr, va) in enumerate(folds)
        ]
        rows = pd.DataFrame(Parallel(n_jobs=n_jobs)(tasks))
        (cache_dir / model).mkdir(parents=True, exist_ok=True)
        for s in todo:
            rows[rows["scenario"] == s["id"]].to_csv(cache_dir / model / f"{_safe(s['id'])}.csv", index=False)
        full = rows[rows["scenario"] == FULL_ID]["macro_f1"]
        msg = f" full macro-F1={full.mean():.4f}" if len(full) else ""
        print(f"  {model:18s} {len(todo):3d} scenarios x {len(folds)} folds in {time.time() - start:5.0f}s{msg}")


def collect(cache_dir, models) -> pd.DataFrame:
    scores = []
    for model in models:
        for f in sorted((cache_dir / model).glob("*.csv")):
            scores.append(pd.read_csv(f))
    return pd.concat(scores, ignore_index=True)


def _holdout_frame(model: str, scenario: dict, params: dict, X_tr, y_tr, X_te, y_te):
    """Fit one pipeline on the training part and predict the holdout once."""
    pipe = fit_pipeline(make_pipeline(model, scenario, params.get(model, {})), model, X_tr, y_tr)
    proba = pipe.predict_proba(X_te)
    frame = pd.DataFrame(proba, columns=[f"p_{c}" for c in C.CLASS_ORDER])
    frame.insert(0, "y_pred", proba.argmax(axis=1))
    frame.insert(0, "y_true", y_te)
    frame.insert(0, "row", X_te.index)
    frame.insert(0, "scenario", scenario["id"])
    frame.insert(0, "model", model)
    return pipe, frame, score(y_te, proba)


def final_models(models, scenarios, params, X_tr, y_tr, X_te, y_te):
    """Refit on the whole training part and score once on the holdout."""
    preds = []
    full = next(s for s in scenarios if s["id"] == FULL_ID)
    for model in models:
        pipe, frame, m = _holdout_frame(model, full, params, X_tr, y_tr, X_te, y_te)
        joblib.dump(pipe, C.MODELS_DIR / f"{model}__full.joblib")
        preds.append(frame)
        print(f"  {model:18s} holdout macro-F1={m['macro_f1']:.4f}  balanced-acc={m['balanced_accuracy']:.4f}")
    return pd.concat(preds, ignore_index=True)


def time_slice_holdout(models, scenarios, params, X_tr, y_tr, X_te, y_te) -> pd.DataFrame:
    """Refit each frozen model on S0, S1 and S2, and score the holdout once per slice.

    Hyper-parameters stay at the values tuned on all 36 columns. The holdout
    plays no part in choosing them. Predictions are written apart from
    ``holdout_preds.csv`` so the all-columns comparison is not mixed with the
    earlier slices.
    """
    slices = [s for s in scenarios if s["type"] == "time_slice"]
    if [s["id"] for s in slices] != ["S0", "S1", "S2"]:
        raise ValueError("time-slice scenarios must be S0, S1, S2 in that order")
    preds = []
    for scenario in slices:
        for model in models:
            pipe, frame, m = _holdout_frame(model, scenario, params, X_tr, y_tr, X_te, y_te)
            joblib.dump(pipe, C.MODELS_DIR / f"{model}__{scenario['id']}.joblib")
            preds.append(frame)
            print(
                f"  {model:18s} {scenario['id']} holdout macro-F1={m['macro_f1']:.4f}  "
                f"macro-P={m['macro_precision']:.4f}  macro-R={m['macro_recall']:.4f}  "
                f"Dropout P/R={m['precision_Dropout']:.3f}/{m['recall_Dropout']:.3f}"
            )
    return pd.concat(preds, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="3-fold x 1 repeat CV, no tuning")
    parser.add_argument("--models", default=",".join(MODELS), help="comma-separated model names")
    parser.add_argument("--scenarios", default="all",
                        help="'all', or comma-separated scenario types/ids (the full set is always included)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (-1 = all cores)")
    args = parser.parse_args(argv)

    C.ensure_dirs()
    t0 = time.time()
    data, split = load_clean()
    scenarios = load_scenarios()
    if args.scenarios != "all":
        wanted = set(args.scenarios.split(","))
        scenarios = [s for s in scenarios if s["id"] == FULL_ID or s["type"] in wanted or s["id"] in wanted]
    models = [m for m in args.models.split(",") if m]
    unknown = set(models) - set(MODELS)
    if unknown:
        raise SystemExit(f"Unknown models {unknown}; choose from {MODELS}")

    features = data.drop(columns="y")
    train = features.iloc[split["train"]]
    test = features.iloc[split["test"]]
    y_tr = data["y"].to_numpy()[split["train"]]
    y_te = data["y"].to_numpy()[split["test"]]

    print("1/4 Tuning hyper-parameters on all 36 columns (training part only)")
    params = tune(models, train, y_tr, scenarios, args.n_jobs, args.quick)

    n_folds, n_rep = (C.QUICK_FOLDS, C.QUICK_REPEATS) if args.quick else (C.CV_FOLDS, C.CV_REPEATS)
    rskf = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_rep, random_state=C.SEED)
    folds = [(i // n_folds, tr, va) for i, (tr, va) in enumerate(rskf.split(train, y_tr))]
    key = hashlib.md5(json.dumps([n_folds, n_rep, params], sort_keys=True, default=str).encode()).hexdigest()[:8]
    cache_dir = C.ARTIFACTS / "cv_cache" / f"{'quick' if args.quick else 'full'}_{key}"
    print(f"2/4 Cross-validation: {len(scenarios)} scenarios, {n_folds} folds x {n_rep} repeats  (cache {cache_dir.name})")
    run_cv(models, scenarios, params, train, y_tr, folds, cache_dir, args.n_jobs)

    scores = collect(cache_dir, models)
    scores.to_csv(C.ARTIFACTS / "cv_scores.csv", index=False)
    if {"S0", "S1", "S2"}.issubset(set(scores["scenario"])):
        print("Time-slice cross-validation (macro-F1 / macro-precision / macro-recall):")
        for model in models:
            bits = []
            for sid in ("S0", "S1", "S2"):
                part = scores[(scores["model"] == model) & (scores["scenario"] == sid)]
                if len(part) and "macro_precision" in part.columns:
                    bits.append(
                        f"{sid}={part['macro_f1'].mean():.4f}"
                        f"/{part['macro_precision'].mean():.4f}"
                        f"/{part['macro_recall'].mean():.4f}"
                    )
            if bits:
                print(f"  {model:18s} " + "  ".join(bits))

    print("3/4 Final models on the holdout (all 36 columns)")
    holdout = final_models(models, scenarios, params, train, y_tr, test, y_te)
    holdout.to_csv(C.ARTIFACTS / "holdout_preds.csv", index=False)

    time_ids = [s["id"] for s in scenarios if s["type"] == "time_slice"]
    if time_ids:
        print("4/4 Time slices on the holdout (same hyper-parameters, each slice's own columns)")
        time_holdout = time_slice_holdout(models, scenarios, params, train, y_tr, test, y_te)
        time_holdout.to_csv(C.ARTIFACTS / "time_slice_holdout_preds.csv", index=False)

    info = {
        "mode": "quick" if args.quick else "full", "cv_folds": n_folds, "cv_repeats": n_rep,
        "seed": C.SEED, "n_train": len(train), "n_test": len(test), "models": models,
        "n_scenarios": len(scenarios), "params": params, "runtime_seconds": round(time.time() - t0),
        "time_slices": time_ids,
        "time_slice_columns": {sid: len(C.TIME_SLICES[sid]) for sid in time_ids},
        "encoding": {
            "nominal_linear": "one-hot",
            "nominal_tree": "pandas category",
            "ordinal": C.ORDINAL,
            "nominal": C.NOMINAL,
        },
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (C.ARTIFACTS / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"Training finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
