"""Step 4 - Model comparison, the time slices, and the leave-one-column-out ablation.

Reads the artifacts written by ``src.train``.

For a column removed on its own, ``drop`` is

    drop = macro-F1(full) - macro-F1(without that column)      (per fold)

A positive drop means the column helped. The 95% confidence interval uses the
Nadeau-Bengio correction for overlapping CV training sets. A drop is marked
significant when that interval excludes 0.

Inputs : artifacts/cv_scores.csv, holdout_preds.csv,
         artifacts/time_slice_holdout_preds.csv, scenarios.json, run_info.json
Outputs: results/tables/*.csv, results/tables/ablation_per_model/*.csv,
         results/plots/*.png,  results/plots/ablation_per_model/*.png,
         results/summary.md
         Time-slice tables are 09 through 14. The written conclusion is RESULTS.md.

Run    : python -m src.evaluate
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold

from src import config as C
from src.preprocess import load_clean, load_scenarios
from src.train import MODELS, score

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "axes.axisbelow": True, "legend.frameon": False,
})

PROBA = [f"p_{c}" for c in C.CLASS_ORDER]
ABL_TABLES = C.RESULTS_TABLES / "ablation_per_model"
ABL_PLOTS = C.RESULTS_PLOTS / "ablation_per_model"
FULL_ID = "full"
SLICE_ORDER = ["S0", "S1", "S2"]
SLICE_MOMENT = {
    "S0": "At enrollment",
    "S1": "After semester 1",
    "S2": "After semester 2",
}
SLICE_COLOR = {"S0": "#E69F00", "S1": "#0072B2", "S2": "#009E73"}
# Metrics for the paired slice comparison. Macro-F1 is the score the project
# already uses. Precision and recall are reported beside it, per class and as
# an unweighted mean. Dropout is the early-warning class.
GAIN_METRICS = [
    "macro_f1", "macro_precision", "macro_recall",
    "precision_Dropout", "recall_Dropout",
    "precision_Enrolled", "recall_Enrolled",
    "precision_Graduate", "recall_Graduate",
]
CONTRASTS = [("S1", "S0"), ("S2", "S1"), ("S2", "S0")]


def save_table(df, name, index=False, folder=None):
    (folder or C.RESULTS_TABLES).mkdir(parents=True, exist_ok=True)
    df.to_csv((folder or C.RESULTS_TABLES) / f"{name}.csv", index=index, float_format="%.4f")


def save_plot(fig, name, folder=None):
    (folder or C.RESULTS_PLOTS).mkdir(parents=True, exist_ok=True)
    fig.savefig((folder or C.RESULTS_PLOTS) / f"{name}.png")
    plt.close(fig)


def corrected_ci(values: np.ndarray, n_folds: int) -> tuple[float, float, float]:
    """Mean and 95% CI with the Nadeau-Bengio correction for repeated k-fold CV.

    var_corrected = (1/k + n_test/n_train) * var, with n_test/n_train = 1/(n_folds-1).
    """
    values = np.asarray(values, dtype=float)
    k = len(values)
    mean = values.mean()
    if k < 2:
        return mean, np.nan, np.nan
    se = np.sqrt((1 / k + 1 / (n_folds - 1)) * values.var(ddof=1))
    half = stats.t.ppf(0.975, k - 1) * se
    return mean, mean - half, mean + half


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Render a DataFrame as a GitHub markdown table."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def model_order(present) -> list[str]:
    """Keep the project model order, then any unexpected name."""
    names = list(present)
    ordered = [m for m in MODELS if m in names]
    return ordered + [m for m in names if m not in ordered]


def model_comparison(cv, holdout, n_folds):
    full = cv[cv["scenario"] == FULL_ID]
    rows = []
    for model, g in full.groupby("model"):
        mean, lo, hi = corrected_ci(g["macro_f1"], n_folds)
        rows.append({"model": model, "macro_f1": mean, "macro_f1_std": g["macro_f1"].std(),
                     "ci95_low": lo, "ci95_high": hi,
                     **{m: g[m].mean() for m in ["balanced_accuracy", "accuracy", "log_loss",
                                                 "f1_Dropout", "f1_Enrolled", "f1_Graduate"]}})
    cv_table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    order = cv_table["model"].tolist()
    save_table(cv_table, "01_model_comparison_cv")

    hrows = []
    for model, g in holdout.groupby("model"):
        hrows.append({"model": model, **score(g["y_true"].to_numpy(), g[PROBA].to_numpy())})
    ho = pd.DataFrame(hrows)
    ho["order"] = ho["model"].map({m: i for i, m in enumerate(order)})
    ho = ho.sort_values("order").drop(columns="order")
    save_table(ho, "02_model_comparison_holdout")

    best = order[0]
    ref = full[full["model"] == best].set_index("fold")["macro_f1"]
    prow = []
    for model in order[1:]:
        d = ref - full[full["model"] == model].set_index("fold")["macro_f1"]
        mean, lo, hi = corrected_ci(d.to_numpy(), n_folds)
        prow.append({"best_model": best, "model": model, "best_minus_model": mean, "ci95_low": lo,
                     "ci95_high": hi, "best_significantly_better": lo > 0})
    pairwise = pd.DataFrame(prow)
    save_table(pairwise, "03_pairwise_vs_best_model")

    gap = full.groupby("model")[["train_macro_f1", "macro_f1"]].mean().reindex(order)
    gap["gap"] = gap["train_macro_f1"] - gap["macro_f1"]
    save_table(gap.reset_index().rename(columns={"macro_f1": "validation_macro_f1"}), "04_overfitting_gap")

    ho_full = ho.set_index("model").reindex(order)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(order))
    ax.bar(x, cv_table["macro_f1"], color="#0072B2", width=0.6, label="CV mean",
           yerr=[cv_table["macro_f1"] - cv_table["ci95_low"], cv_table["ci95_high"] - cv_table["macro_f1"]],
           capsize=4)
    ax.scatter(x, ho_full["macro_f1"], color="#D55E00", zorder=3, s=40, label="holdout (20%)")
    for xi, v in zip(x, cv_table["macro_f1"]):
        ax.text(xi, v / 2, f"{v:.3f}", ha="center", color="white", fontweight="bold")
    ax.set_xticks(x, order, rotation=20)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on all 36 columns (error bar = corrected 95% CI)")
    ax.legend(loc="upper left")
    save_plot(fig, "01_model_macro_f1")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.26
    for i, cls in enumerate(C.CLASS_ORDER):
        ax.bar(x + (i - 1) * w, cv_table[f"f1_{cls}"], width=w, color=C.CLASS_COLOR[cls], label=cls)
    ax.set_xticks(x, order, rotation=20)
    ax.set_ylabel("F1 (CV mean)")
    ax.set_ylim(0, 1)
    ax.set_title("F1 per class on all 36 columns")
    ax.legend(ncol=3, loc="upper left")
    save_plot(fig, "02_per_class_f1")

    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.bar(x - 0.2, gap["train_macro_f1"], width=0.4, color="#999999", label="training folds")
    ax.bar(x + 0.2, gap["macro_f1"], width=0.4, color="#0072B2", label="validation folds")
    ax.set_xticks(x, order, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro-F1")
    ax.set_title("Overfitting check: training vs validation score")
    ax.legend(ncol=2, loc="upper left")
    save_plot(fig, "03_overfitting_gap")
    return cv_table, ho, pairwise, gap, order


def per_class_and_confusion(holdout, order):
    rows = []
    ncols = 3
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.9 * nrows), layout="constrained")
    for ax, model in zip(np.atleast_1d(axes).ravel(), order):
        g = holdout[holdout["model"] == model]
        p, r, f, s = precision_recall_fscore_support(g["y_true"], g["y_pred"], labels=[0, 1, 2], zero_division=0)
        for i, cls in enumerate(C.CLASS_ORDER):
            rows.append({"model": model, "class": cls, "precision": p[i], "recall": r[i], "f1": f[i], "support": s[i]})
        cm = confusion_matrix(g["y_true"], g["y_pred"], labels=[0, 1, 2], normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(3), C.CLASS_ORDER)
        ax.set_yticks(range(3), C.CLASS_ORDER)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(model)
    for ax in np.atleast_1d(axes).ravel()[len(order):]:
        ax.axis("off")
    fig.suptitle("Holdout confusion matrices, all 36 columns (rows sum to 1)", fontsize=13)
    save_plot(fig, "04_confusion_matrices_holdout")
    table = pd.DataFrame(rows)
    save_table(table, "05_per_class_report_holdout")
    return table


def roc_pr_best(holdout, best):
    g = holdout[holdout["model"] == best]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for i, cls in enumerate(C.CLASS_ORDER):
        y = (g["y_true"] == i).astype(int)
        fpr, tpr, _ = roc_curve(y, g[f"p_{cls}"])
        prec, rec, _ = precision_recall_curve(y, g[f"p_{cls}"])
        axes[0].plot(fpr, tpr, color=C.CLASS_COLOR[cls], label=f"{cls} (AUC {auc(fpr, tpr):.3f})")
        axes[1].plot(rec, prec, color=C.CLASS_COLOR[cls], label=f"{cls} (AUC {auc(rec, prec):.3f})")
        axes[1].axhline(y.mean(), color=C.CLASS_COLOR[cls], ls=":", lw=1)
    axes[0].plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC, one-vs-rest")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (dotted = class share)")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "lower left")
    fig.suptitle(f"Best model ({best}) on the holdout, all 36 columns", fontsize=13)
    save_plot(fig, "05_roc_pr_best_model")


def ablation_long(cv, scenarios, n_folds):
    """One row per (model, removed column): paired drop against all 36 columns."""
    rows = []
    by_id = {s["id"]: s for s in scenarios}
    for (model, sid), g in cv.groupby(["model", "scenario"]):
        s = by_id.get(sid)
        if s is None or not s["reference"]:
            continue
        ref = cv[(cv["model"] == model) & (cv["scenario"] == s["reference"])].set_index("fold")["macro_f1"]
        scen = g.set_index("fold")["macro_f1"]
        d = (ref - scen).dropna()
        mean, lo, hi = corrected_ci(d.to_numpy(), n_folds)
        removed = s["removed"][0]
        rows.append({
            "model": model, "scenario": sid, "type": s["type"], "column": removed,
            "group": C.GROUP_OF.get(removed, ""),
            "reference_macro_f1": ref.mean(), "scenario_macro_f1": scen.mean(),
            "drop": mean, "drop_std": d.std(), "ci95_low": lo, "ci95_high": hi,
            "significant": bool(lo > 0 or hi < 0), "folds_with_positive_drop": int((d > 0).sum()),
            "n_folds": len(d),
            "drop_f1_Enrolled": (cv[(cv["model"] == model) & (cv["scenario"] == s["reference"])]["f1_Enrolled"].mean()
                                 - g["f1_Enrolled"].mean()),
        })
    long = pd.DataFrame(rows)
    save_table(long, "07_ablation_all_models_long")
    return long


def ablation_per_model(long, order):
    models = [m for m in order if m in set(long["model"])]
    for model in models:
        g = long[long["model"] == model].sort_values("drop", ascending=False)
        save_table(g.drop(columns="model"), f"ablation_{model}", folder=ABL_TABLES)
        loco = g.sort_values("drop")
        fig, ax = plt.subplots(figsize=(8.5, 10))
        colors = ["#D55E00" if s else "#999999" for s in loco["significant"]]
        ax.barh([C.short(c) for c in loco["column"]], loco["drop"], color=colors,
                xerr=[loco["drop"] - loco["ci95_low"], loco["ci95_high"] - loco["drop"]], capsize=2)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("drop in macro-F1 when the column is removed (positive = column helps)")
        ax.set_title(f"{model}: leave-one-column-out (orange = CI excludes 0)")
        save_plot(fig, f"loco_{model}", folder=ABL_PLOTS)


def aggregate_columns(long):
    """Combine the leave-one-column-out results of every model into one ranking."""
    part = long.copy()
    part["rank"] = part.groupby("model")["drop"].rank(ascending=False, method="min")
    wide = part.pivot(index="column", columns="model", values="drop")
    wide = wide[[m for m in model_order(wide.columns) if m in wide.columns]]
    summary = pd.DataFrame({
        "column": wide.index,
        "group": [C.GROUP_OF[c] for c in wide.index],
        "mean_drop": wide.mean(axis=1).to_numpy(),
        "min_drop": wide.min(axis=1).to_numpy(),
        "max_drop": wide.max(axis=1).to_numpy(),
        "mean_rank": part.pivot(index="column", columns="model", values="rank").mean(axis=1).to_numpy(),
        "n_models_top5": part[part["rank"] <= 5].groupby("column").size().reindex(wide.index, fill_value=0).to_numpy(),
        "n_models_significant_positive": part[part["significant"] & (part["drop"] > 0)]
        .groupby("column").size().reindex(wide.index, fill_value=0).to_numpy(),
        "sign": np.where((wide > 0).all(axis=1), "helps in all models",
                         np.where((wide < 0).all(axis=1), "hurts in all models", "mixed")),
    })
    summary = summary.join(wide.add_prefix("drop_").reset_index(drop=True))
    summary = summary.sort_values("mean_drop", ascending=False).reset_index(drop=True)
    save_table(summary, "08_ablation_summary_loco")
    return summary, wide


def heatmap(wide, title, name, figsize):
    wide = wide.loc[wide.mean(axis=1).sort_values(ascending=False).index]
    lim = max(abs(np.nanmin(wide.to_numpy())), abs(np.nanmax(wide.to_numpy())), 1e-3)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(wide.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(wide.shape[1]), wide.columns, rotation=30, ha="right")
    ax.set_yticks(range(wide.shape[0]), [C.short(c) for c in wide.index])
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            v = wide.iloc[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > lim * 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.6, label="drop in macro-F1 (red = column helps)")
    ax.set_title(title)
    save_plot(fig, name)


def aggregated_bar(summary):
    s = summary.sort_values("mean_drop")
    fig, ax = plt.subplots(figsize=(8.5, 10))
    ax.barh([C.short(c) for c in s["column"]], s["mean_drop"], color="#0072B2", label="mean over models")
    ax.hlines(range(len(s)), s["min_drop"], s["max_drop"], color="black", lw=1, label="min-max over models")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("drop in macro-F1 when the column is removed")
    ax.set_title("Leave-one-column-out, aggregated over models")
    ax.legend(loc="lower right")
    save_plot(fig, "08_ablation_loco_aggregated")


def _mean_ci(values: pd.Series, n_folds: int, name: str) -> dict:
    mean, lo, hi = corrected_ci(values.to_numpy(), n_folds)
    return {name: mean, f"{name}_ci_low": lo, f"{name}_ci_high": hi}


def _ordered_slices(df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["model_order"] = out["model"].map({m: i for i, m in enumerate(order)})
    out["slice_order"] = out["slice"].map({s: i for i, s in enumerate(SLICE_ORDER)})
    return out.sort_values(["model_order", "slice_order"]).drop(columns=["model_order", "slice_order"])


def majority_baseline(info: dict) -> tuple[pd.DataFrame, dict]:
    """Always predict the majority class of the training rows.

    The rule uses no columns, so it is the same number at every time slice.
    Cross-validation takes the majority class inside each training fold. The
    holdout takes the majority class of the whole training part.
    """
    data, split = load_clean()
    y_all = data["y"].to_numpy()
    y_tr = y_all[split["train"]]
    y_te = y_all[split["test"]]
    n_folds, n_repeats = info["cv_folds"], info["cv_repeats"]
    splitter = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=C.SEED)
    rows = []
    dummy = np.zeros((len(y_tr), 1))
    for fold_id, (tr, va) in enumerate(splitter.split(dummy, y_tr)):
        majority = int(np.bincount(y_tr[tr], minlength=3).argmax())
        proba = np.zeros((len(va), 3))
        proba[:, majority] = 1.0
        rows.append({"fold": fold_id, "repeat": fold_id // n_folds, "majority": majority, **score(y_tr[va], proba)})
    folds = pd.DataFrame(rows)
    if not (folds["majority"] == C.CLASS_TO_INT["Graduate"]).all():
        raise RuntimeError("The training-fold majority class is not Graduate")
    majority = int(np.bincount(y_tr, minlength=3).argmax())
    proba = np.zeros((len(y_te), 3))
    proba[:, majority] = 1.0
    return folds, score(y_te, proba)


def time_slice_tables(cv: pd.DataFrame, holdout: pd.DataFrame, scenarios: list[dict],
                      order: list[str], n_folds: int):
    """Cross-validation and holdout precision, recall and macro-F1 at S0, S1 and S2."""
    needed = set(GAIN_METRICS)
    missing = needed - set(cv.columns)
    if missing:
        raise SystemExit(
            "Time-slice rows have no precision/recall columns "
            f"({sorted(missing)}). Re-run python -m src.train."
        )
    present = set(cv["scenario"])
    if not set(SLICE_ORDER).issubset(present):
        raise SystemExit("cv_scores.csv is missing S0, S1 or S2. Re-run python -m src.train.")
    n_columns = {s["id"]: s["n_columns"] for s in scenarios if s["type"] == "time_slice"}
    if set(SLICE_ORDER) - set(n_columns):
        raise SystemExit("scenarios.json has no S0/S1/S2. Re-run python -m src.preprocess.")
    part = cv[cv["scenario"].isin(SLICE_ORDER)]
    gap = (part["macro_recall"] - part["balanced_accuracy"]).abs().max()
    if gap > 1e-8:
        raise RuntimeError(f"macro-recall and balanced accuracy differ by {gap}")

    rows = []
    class_rows = []
    for (model, sid), g in part.groupby(["model", "scenario"]):
        row = {
            "model": model, "slice": sid, "moment": SLICE_MOMENT[sid],
            "n_columns": n_columns[sid], "accuracy": g["accuracy"].mean(),
        }
        for metric in ("macro_f1", "macro_precision", "macro_recall", "precision_Dropout", "recall_Dropout"):
            stats_i = _mean_ci(g[metric], n_folds, metric)
            if metric in ("precision_Dropout", "recall_Dropout"):
                del stats_i[metric]
            row.update(stats_i)
        for cls in C.CLASS_ORDER:
            row[f"precision_{cls}"] = g[f"precision_{cls}"].mean()
            row[f"recall_{cls}"] = g[f"recall_{cls}"].mean()
            row[f"f1_{cls}"] = g[f"f1_{cls}"].mean()
            for metric in ("precision", "recall", "f1"):
                mean, lo, hi = corrected_ci(g[f"{metric}_{cls}"].to_numpy(), n_folds)
                class_rows.append({
                    "model": model, "slice": sid, "moment": SLICE_MOMENT[sid], "class": cls,
                    "metric": metric, "mean": mean, "ci95_low": lo, "ci95_high": hi,
                })
        rows.append(row)
    cv_table = _ordered_slices(pd.DataFrame(rows), order)
    per_class = pd.DataFrame(class_rows)
    per_class["model_order"] = per_class["model"].map({m: i for i, m in enumerate(order)})
    per_class["slice_order"] = per_class["slice"].map({s: i for i, s in enumerate(SLICE_ORDER)})
    per_class["class_order"] = per_class["class"].map({c: i for i, c in enumerate(C.CLASS_ORDER)})
    per_class["metric_order"] = per_class["metric"].map({"precision": 0, "recall": 1, "f1": 2})
    per_class = per_class.sort_values(
        ["model_order", "slice_order", "class_order", "metric_order"]
    ).drop(columns=["model_order", "slice_order", "class_order", "metric_order"])
    save_table(cv_table, "09_time_slice_cv")
    save_table(per_class, "10_time_slice_per_class_cv")

    hrows = []
    hclass = []
    for (model, sid), g in holdout.groupby(["model", "scenario"]):
        m = score(g["y_true"].to_numpy(), g[PROBA].to_numpy())
        hrows.append({
            "model": model, "slice": sid, "moment": SLICE_MOMENT[sid], "n_columns": n_columns[sid], **m,
        })
        p, r, f, support = precision_recall_fscore_support(
            g["y_true"], g["y_pred"], labels=[0, 1, 2], zero_division=0
        )
        for i, cls in enumerate(C.CLASS_ORDER):
            hclass.append({
                "model": model, "slice": sid, "moment": SLICE_MOMENT[sid], "class": cls,
                "precision": p[i], "recall": r[i], "f1": f[i], "support": support[i],
            })
    ho_table = _ordered_slices(pd.DataFrame(hrows), order)
    ho_class = pd.DataFrame(hclass)
    ho_class["model_order"] = ho_class["model"].map({m: i for i, m in enumerate(order)})
    ho_class["slice_order"] = ho_class["slice"].map({s: i for i, s in enumerate(SLICE_ORDER)})
    ho_class["class_order"] = ho_class["class"].map({c: i for i, c in enumerate(C.CLASS_ORDER)})
    ho_class = ho_class.sort_values(["model_order", "slice_order", "class_order"]).drop(
        columns=["model_order", "slice_order", "class_order"]
    )
    save_table(ho_table, "11_time_slice_holdout")
    save_table(ho_class, "12_time_slice_per_class_holdout")

    grows = []
    for model in order:
        for later, earlier in CONTRASTS:
            a = part[(part["model"] == model) & (part["scenario"] == later)].set_index("fold").sort_index()
            b = part[(part["model"] == model) & (part["scenario"] == earlier)].set_index("fold").sort_index()
            if a.index.duplicated().any() or b.index.duplicated().any() or not a.index.equals(b.index):
                raise RuntimeError(f"{model}: {later} and {earlier} are not on the same folds")
            for metric in GAIN_METRICS:
                d = a[metric] - b[metric]
                if d.isna().any():
                    raise RuntimeError(f"{model} {later} minus {earlier}: {metric} is missing on a fold")
                mean, lo, hi = corrected_ci(d.to_numpy(), n_folds)
                grows.append({
                    "model": model, "later": later, "earlier": earlier,
                    "contrast": f"{later} minus {earlier}",
                    "later_moment": SLICE_MOMENT[later], "earlier_moment": SLICE_MOMENT[earlier],
                    "metric": metric, "gain": mean, "ci95_low": lo, "ci95_high": hi,
                    "interval_excludes_0": bool(lo > 0 or hi < 0),
                    "folds_later_ahead": int((d > 0).sum()), "n_folds": len(d),
                })
    gains = pd.DataFrame(grows)
    save_table(gains, "13_time_slice_paired_gains")
    return cv_table, per_class, ho_table, ho_class, gains


def time_slice_baseline_table(folds: pd.DataFrame, holdout_metrics: dict, n_folds: int) -> pd.DataFrame:
    """One CV row and one holdout row for the always-Graduate rule."""
    row = {"split": "CV", "rule": "Always Graduate"}
    for metric in ("macro_f1", "macro_precision", "macro_recall",
                   "precision_Dropout", "recall_Dropout",
                   "precision_Enrolled", "recall_Enrolled",
                   "precision_Graduate", "recall_Graduate"):
        row.update(_mean_ci(folds[metric], n_folds, metric))
    hold = {"split": "holdout", "rule": "Always Graduate", **{
        metric: holdout_metrics[metric] for metric in (
            "macro_f1", "macro_precision", "macro_recall",
            "precision_Dropout", "recall_Dropout",
            "precision_Enrolled", "recall_Enrolled",
            "precision_Graduate", "recall_Graduate",
        )
    }}
    table = pd.DataFrame([row, hold])
    save_table(table, "14_time_slice_baseline")
    return table


def _s2_matches_full(cv: pd.DataFrame) -> float:
    """Largest absolute fold difference in macro-F1 between S2 and the full scenario.

    The two scenarios use the same columns. A value near zero means the
    time-slice rerun reproduced the earlier all-columns scores.
    """
    full = cv.loc[cv["scenario"] == FULL_ID, ["model", "fold", "macro_f1"]]
    s2 = cv.loc[cv["scenario"] == "S2", ["model", "fold", "macro_f1"]]
    merged = full.merge(s2, on=["model", "fold"], suffixes=("_full", "_s2"))
    if merged.empty:
        return float("nan")
    return float((merged["macro_f1_full"] - merged["macro_f1_s2"]).abs().max())


def _holdout_s2_agreement(full_holdout: pd.DataFrame, time_holdout: pd.DataFrame) -> float:
    """Share of holdout predictions that differ between the full model and S2."""
    left = full_holdout[["model", "row", "y_pred"]].rename(columns={"y_pred": "y_full"})
    right = time_holdout.loc[time_holdout["scenario"] == "S2", ["model", "row", "y_pred"]]
    merged = left.merge(right, on=["model", "row"])
    if merged.empty:
        return float("nan")
    return float((merged["y_full"] != merged["y_pred"]).mean())


def _grouped_bars(ax, table, models, value, lo_col=None, hi_col=None):
    x = np.arange(len(models))
    width = 0.25
    for i, sid in enumerate(SLICE_ORDER):
        part = table[table["slice"] == sid].set_index("model").reindex(models)
        kwargs = {}
        if lo_col is not None:
            kwargs["yerr"] = [part[value] - part[lo_col], part[hi_col] - part[value]]
            kwargs["capsize"] = 2
        ax.bar(x + (i - 1) * width, part[value], width=width, color=SLICE_COLOR[sid],
               label=SLICE_MOMENT[sid], **kwargs)
    ax.set_xticks(x, models, rotation=20)
    ax.set_ylim(0, 1)
    return x, width


def time_slice_plots(cv_table, ho_table, baseline_f1):
    models = [m for m in cv_table["model"].drop_duplicates() if m in set(ho_table["model"])]
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    x, width = _grouped_bars(ax, cv_table, models, "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high")
    for i, sid in enumerate(SLICE_ORDER):
        part = ho_table[ho_table["slice"] == sid].set_index("model").reindex(models)
        ax.scatter(x + (i - 1) * width, part["macro_f1"], color="black", s=14, zorder=3)
    ax.axhline(baseline_f1, color="#666666", ls="--", lw=1, label=f"Always Graduate ({baseline_f1:.3f})")
    ax.scatter([], [], color="black", s=14, label="holdout")
    ax.set_ylabel("macro-F1")
    ax.set_title("Time slices: macro-F1 (bar = CV mean, whisker = corrected 95% CI, dot = holdout)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    save_plot(fig, "09_time_slice_macro_f1")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", sharey=True)
    specs = [
        ("macro_precision", "macro_precision_ci_low", "macro_precision_ci_high", "macro-precision"),
        ("macro_recall", "macro_recall_ci_low", "macro_recall_ci_high", "macro-recall"),
    ]
    for ax, (value, lo, hi, label) in zip(axes, specs):
        _grouped_bars(ax, cv_table, models, value, lo, hi)
        ax.set_ylabel(label)
        ax.set_title(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("Time slices: macro precision and macro recall (corrected 95% CI)", fontsize=13)
    save_plot(fig, "10_time_slice_macro_precision_recall")

    for name, prefix, ylabel in (
        ("11_time_slice_recall", "recall", "recall"),
        ("12_time_slice_precision", "precision", "precision"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained", sharey=True)
        for ax, cls in zip(axes, C.CLASS_ORDER):
            _grouped_bars(ax, cv_table, models, f"{prefix}_{cls}")
            ax.set_title(cls)
            ax.set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3)
        fig.suptitle(f"Time slices: {ylabel} of each class (CV mean)", fontsize=13)
        save_plot(fig, name)


def _gain_view(gains: pd.DataFrame, metric: str, order: list[str]) -> pd.DataFrame:
    """One row per model: the three paired gains for a single metric."""
    rows = []
    part = gains[gains["metric"] == metric]
    for model in order:
        row = {"model": model}
        for later, earlier in CONTRASTS:
            g = part[(part["model"] == model) & (part["later"] == later) & (part["earlier"] == earlier)].iloc[0]
            key = f"{later}_minus_{earlier}"
            row[key] = g["gain"]
            row[f"{key}_low"] = g["ci95_low"]
            row[f"{key}_high"] = g["ci95_high"]
            row[f"{key}_excludes_0"] = bool(g["interval_excludes_0"])
        rows.append(row)
    return pd.DataFrame(rows)


def time_slice_lines(cv_table, ho_table, gains, baseline, order, s2_delta, holdout_disagree) -> list[str]:
    """Markdown section for results/summary.md. The written conclusion is in RESULTS.md."""
    macro_cols = [
        "model", "moment", "n_columns", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
        "macro_precision", "macro_precision_ci_low", "macro_precision_ci_high",
        "macro_recall", "macro_recall_ci_low", "macro_recall_ci_high",
    ]
    class_cols = [
        "model", "moment",
        "precision_Dropout", "recall_Dropout",
        "precision_Enrolled", "recall_Enrolled",
        "precision_Graduate", "recall_Graduate",
    ]
    ho_cols = ["model", "moment", "macro_f1", "macro_precision", "macro_recall",
               "precision_Dropout", "recall_Dropout", "precision_Enrolled", "recall_Enrolled",
               "precision_Graduate", "recall_Graduate"]
    base_cols = [c for c in ("split", "rule", "macro_f1", "macro_precision", "macro_recall",
                             "recall_Dropout", "precision_Dropout", "recall_Graduate") if c in baseline.columns]
    lines = [
        "## Time slices: at enrollment, after semester 1, after semester 2",
        "",
        "Same six models, same frozen hyper-parameters (tuned on all 36 columns), "
        "same 15 folds, same preprocessing. The only change is which columns the model may use. "
        "Each later slice keeps the earlier columns.",
        "",
        "| Slice | Moment | Columns |",
        "| --- | --- | ---: |",
        "| S0 | At enrollment | 24 |",
        "| S1 | After semester 1 | 30 |",
        "| S2 | After semester 2 | 36 |",
        "",
        "The predicted class is the one with the highest probability. "
        "Macro-precision, macro-recall and macro-F1 are the unweighted means of the three "
        "class-wise scores. Macro-F1 is the mean of the F1 scores, not the harmonic mean of "
        "macro-precision and macro-recall. Macro-recall equals balanced accuracy.",
        "",
        "A paired gain is the later slice minus the earlier slice on the same fold. "
        "Positive means the later slice scored higher. The interval is the corrected 95% "
        "interval used in the ablation. It is not adjusted for the number of models, "
        "contrasts and metrics in this section.",
        "",
        "Hyper-parameters were chosen on all 36 columns and then frozen, including at "
        "enrollment. Fee, debtor and scholarship stay in the enrollment block, which is "
        "where this project groups them; the file does not date those flags.",
        "",
        f"S2 uses the same columns as scenario `full`. The largest absolute fold difference "
        f"in macro-F1 between them is {s2_delta:.6f}. "
        f"The share of holdout predictions that disagree between the full model and S2 is "
        f"{holdout_disagree:.6f}.",
        "",
        "The written conclusion is in `RESULTS.md`. Tables: "
        "`09_time_slice_cv.csv`, `10_time_slice_per_class_cv.csv`, "
        "`11_time_slice_holdout.csv`, `12_time_slice_per_class_holdout.csv`, "
        "`13_time_slice_paired_gains.csv`, `14_time_slice_baseline.csv`.",
        "",
        "### Cross-validation",
        "",
        md_table(cv_table[macro_cols]),
        "",
        "Precision and recall by class (CV mean):",
        "",
        md_table(cv_table[class_cols]),
        "",
        "### Holdout",
        "",
        "Refit on the training rows with that slice's columns, scored once on the 885 holdout rows. "
        "The holdout was not used to choose the model or the slice.",
        "",
        md_table(ho_table[ho_cols]),
        "",
        "### Paired gains",
        "",
        "Macro-F1:",
        "",
        md_table(_gain_view(gains, "macro_f1", order)),
        "",
        "Macro-precision:",
        "",
        md_table(_gain_view(gains, "macro_precision", order)),
        "",
        "Macro-recall:",
        "",
        md_table(_gain_view(gains, "macro_recall", order)),
        "",
        "Dropout precision:",
        "",
        md_table(_gain_view(gains, "precision_Dropout", order)),
        "",
        "Dropout recall:",
        "",
        md_table(_gain_view(gains, "recall_Dropout", order)),
        "",
        "### Always predicting Graduate",
        "",
        "This rule does not use the time slice. Dropout recall is 0 because it never predicts Dropout.",
        "",
        md_table(baseline[base_cols]),
        "",
    ]
    return lines


def write_summary(info, cv_table, ho, pairwise, gap, loco_summary, time_lines=None):
    best = cv_table.iloc[0]["model"]
    cols = ["model", "macro_f1", "ci95_low", "ci95_high", "balanced_accuracy", "accuracy",
            "f1_Dropout", "f1_Enrolled", "f1_Graduate"]
    top = loco_summary.head(15)[["column", "group", "mean_drop", "min_drop", "max_drop",
                                 "mean_rank", "n_models_top5", "n_models_significant_positive", "sign"]]
    text = [
        "# Results summary (auto-generated by `python -m src.evaluate`)",
        "",
        f"Run mode: **{info['mode']}** - {info['cv_folds']}-fold CV x {info['cv_repeats']} repeats on "
        f"{info['n_train']} training rows, holdout of {info['n_test']} rows, {info['n_scenarios']} scenarios.",
        "",
        "Encoding: nominal columns, including application mode, are one-hot for logistic "
        "regression and k-NN, and pandas categories for the tree models. Application order "
        "is the only ordinal column (0 = first choice, 9 = last).",
        "",
        "## All 36 columns",
        "",
        "Cross-validation (mean over folds, corrected 95% CI):",
        "",
        md_table(cv_table[cols]),
        "",
        "Holdout (20%, never used during tuning or CV):",
        "",
        md_table(ho[["model", "macro_f1", "macro_precision", "macro_recall", "accuracy", "f1_Enrolled"]]),
        "",
        f"Best model by CV: **{best}**. Paired difference to the others:",
        "",
        md_table(pairwise[["model", "best_minus_model", "ci95_low", "ci95_high", "best_significantly_better"]]),
        "",
        "Overfitting gap (train minus validation macro-F1):",
        "",
        md_table(gap.reset_index()[["model", "train_macro_f1", "macro_f1", "gap"]]),
        "",
        "## Leave-one-column-out",
        "",
        "Drop = macro-F1(all columns) - macro-F1(without this column). "
        "Positive means the column helped. Top 15 by mean drop over models:",
        "",
        md_table(top),
        "",
    ]
    if time_lines:
        text.extend(time_lines)
    (C.RESULTS_DIR / "summary.md").write_text("\n".join(text), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    C.ensure_dirs()
    info = json.loads((C.ARTIFACTS / "run_info.json").read_text())
    cv = pd.read_csv(C.ARTIFACTS / "cv_scores.csv")
    holdout = pd.read_csv(C.ARTIFACTS / "holdout_preds.csv")
    scenarios = load_scenarios()
    n_folds = info["cv_folds"]

    if "scenario" in holdout.columns:
        holdout = holdout[holdout["scenario"] == FULL_ID].copy()

    print("Model comparison on all 36 columns")
    cv_table, ho, pairwise, gap, order = model_comparison(cv, holdout, n_folds)
    per_class_and_confusion(holdout, order)
    roc_pr_best(holdout, order[0])

    print("Leave-one-column-out ablation")
    long = ablation_long(cv, scenarios, n_folds)
    ablation_per_model(long, order)
    loco_summary, loco_wide = aggregate_columns(long)
    heatmap(loco_wide, "Leave-one-column-out drop per model (reference: all 36 columns)",
            "07_ablation_loco_heatmap", figsize=(10, 13))
    aggregated_bar(loco_summary)

    print("Time slices: at enrollment, after semester 1, after semester 2")
    time_path = C.ARTIFACTS / "time_slice_holdout_preds.csv"
    if not time_path.exists():
        raise SystemExit("Missing artifacts/time_slice_holdout_preds.csv. Re-run python -m src.train.")
    time_holdout = pd.read_csv(time_path)
    cv_time, _, ho_time, _, gains = time_slice_tables(cv, time_holdout, scenarios, order, n_folds)
    base_folds, base_holdout = majority_baseline(info)
    baseline = time_slice_baseline_table(base_folds, base_holdout, n_folds)
    s2_delta = _s2_matches_full(cv)
    holdout_disagree = _holdout_s2_agreement(holdout, time_holdout)
    print(f"  S2 vs full: max |macro-F1| per fold = {s2_delta:.6f}; "
          f"holdout predictions that differ = {holdout_disagree:.6f}")
    time_slice_plots(cv_time, ho_time, float(base_folds["macro_f1"].mean()))
    time_lines = time_slice_lines(
        cv_time, ho_time, gains, baseline, order, s2_delta, holdout_disagree
    )
    write_summary(info, cv_table, ho, pairwise, gap, loco_summary, time_lines)

    print(cv_table[["model", "macro_f1", "ci95_low", "ci95_high", "f1_Enrolled"]].to_string(index=False))
    print(loco_summary.head(10)[["column", "mean_drop", "sign"]].to_string(index=False))
    print(f"Tables -> {C.RESULTS_TABLES}\nPlots  -> {C.RESULTS_PLOTS}\nSummary -> {C.RESULTS_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
