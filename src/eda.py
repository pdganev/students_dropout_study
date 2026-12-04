"""Step 1 - Reproducible exploratory data analysis (EDA).

Answers four questions before any model is trained:
  1. What exactly is the label and how imbalanced is it?
  2. Which data-quality traps exist (zeros that mean "missing", duplicated
     information, rare categories, year-level variables)?
  3. Which columns separate the three classes, on their own and per group?
  4. Which columns repeat each other (important for reading the ablation)?

Inputs : data.csv
Outputs: eda/tables/NN_*.csv   - every number quoted in README / REPORT
         eda/plots/NN_*.png    - every figure
         eda/findings.md       - short auto-generated summary of the key facts

Run    : python -m src.eda
"""

import argparse
import math
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src import config as C
from src.preprocess import build_preprocessor

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "legend.frameon": False,
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(C.EDA_TABLES / f"{name}.csv", index=index, float_format="%.4f")


def save_plot(fig, name: str) -> None:
    fig.savefig(C.EDA_PLOTS / f"{name}.png")
    plt.close(fig)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V (Bergsma, 2013). 0 = no association, 1 = perfect."""
    table = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def epsilon_squared(x: pd.Series, y: pd.Series) -> float:
    """Kruskal-Wallis effect size: how differently the classes rank on x (0..1)."""
    groups = [x[y == label].to_numpy() for label in C.CLASS_ORDER]
    h, _ = stats.kruskal(*groups)
    return float(h / (len(x) - 1))


def stacked_share_barh(ax, share: pd.DataFrame, labels: list[str], min_label: float = 0.08) -> None:
    """Horizontal 100% stacked bars with one segment per class."""
    left = np.zeros(len(share))
    y = np.arange(len(share))
    for cls in C.CLASS_ORDER:
        width = share[cls].to_numpy()
        ax.barh(y, width, left=left, color=C.CLASS_COLOR[cls], height=0.7, label=cls)
        for i, v in enumerate(width):
            if v >= min_label:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontsize=8)
        left += width
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)


def class_legend(fig) -> None:
    handles = [Patch(facecolor=C.CLASS_COLOR[c], label=c) for c in C.CLASS_ORDER]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)


# ---------------------------------------------------------------------------
# Analyses (each writes its own table and/or plot)
# ---------------------------------------------------------------------------
def column_catalog(df):
    rows = []
    for col in C.ALL_FEATURES:
        if col in C.ORDINAL:
            kind = "ordinal"
        elif col in C.CODE_COLUMNS:
            kind = "nominal code"
        elif col in C.BINARY:
            kind = "binary"
        else:
            kind = "numeric"
        slice_ = next(s for s in ["S0", "S1", "S2"] if col in C.TIME_SLICES[s])
        rows.append({
            "column": col, "group": C.GROUP_OF[col], "available_from": C.TIME_SLICE_LABEL[slice_],
            "type": kind, "n_unique": df[col].nunique(), "min": df[col].min(), "max": df[col].max(),
        })
    save_table(pd.DataFrame(rows), "01_column_catalog")


def data_quality(df):
    facts = []
    facts.append(("rows", len(df), "students in the file"))
    facts.append(("missing_values", int(df.isna().sum().sum()), "no NaN anywhere"))
    facts.append(("duplicate_rows", int(df.duplicated().sum()), "exact duplicate rows"))

    no_record = (df["Curricular units 1st sem (enrolled)"] == 0) & (df["Curricular units 2nd sem (enrolled)"] == 0)
    all_zero = bool((df.loc[no_record, C.SEM1 + C.SEM2] == 0).all().all())
    facts.append(("no_academic_record_rows", int(no_record.sum()),
                  f"0 enrolled units in both semesters; all 12 academic fields are 0: {all_zero}"))
    mix = df.loc[no_record, C.TARGET].value_counts()
    for cls in C.CLASS_ORDER:
        facts.append((f"no_academic_record_{cls}", int(mix.get(cls, 0)),
                      "label mix of those rows - zeros are NOT a clean dropout signal"))

    for sem, cols in [("1st", C.SEM1), ("2nd", C.SEM2)]:
        grade, approved = df[cols[4]], df[cols[3]]
        facts.append((f"grade0_equals_approved0_{sem}", bool(((grade == 0) == (approved == 0)).all()),
                      "grade is 0 exactly when no unit was approved - 0 means 'no average', not 'grade 0/20'"))

    same = bool((df["International"] == (df["Nacionality"] != 1).astype(int)).all())
    facts.append(("international_equals_non_portuguese", same,
                  "International is just 'Nacionality != Portuguese' - same information twice"))
    for col in ["Unemployment rate", "Inflation rate", "GDP"]:
        facts.append((f"distinct_values_{col}", df[col].nunique(),
                      "macro variables describe the YEAR, not the student"))
    for col in ["Educational special needs", "International"]:
        facts.append((f"positives_{col}", int(df[col].sum()), "rare binary flag"))
    for col in C.CODE_COLUMNS:
        vc = df[col].value_counts()
        facts.append((f"rare_levels_{col}", int((vc < 10).sum()), f"levels with fewer than 10 students (of {len(vc)})"))
    save_table(pd.DataFrame(facts, columns=["check", "value", "meaning"]), "02_data_quality")
    return dict((k, v) for k, v, _ in facts)


def column_distributions(df):
    cols = C.ALL_FEATURES
    ncols = 6
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, nrows * 2.6), layout="constrained")
    for ax, col in zip(axes.ravel(), cols):
        s = df[col]
        if s.nunique() <= 15:
            vc = s.value_counts().sort_index()
            ax.bar(range(len(vc)), vc.to_numpy(), color="#0072B2", width=0.8)
            ax.set_xticks(range(len(vc)), vc.index.astype(str), rotation=60, fontsize=6)
        else:
            ax.hist(s, bins=30, color="#0072B2", edgecolor="white")
        ax.set_title(textwrap.fill(C.short(col), 28), fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle("Distribution of every feature", fontsize=14)
    save_plot(fig, "01_column_distributions")


def target_distribution(df):
    counts = df[C.TARGET].value_counts().reindex(C.CLASS_ORDER)
    share = counts / counts.sum()
    save_table(pd.DataFrame({"class": C.CLASS_ORDER, "count": counts.to_numpy(), "share": share.to_numpy()}),
               "03_target_distribution")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(C.CLASS_ORDER, counts, color=[C.CLASS_COLOR[c] for c in C.CLASS_ORDER], width=0.7)
    for b, n, p in zip(bars, counts, share):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 30, f"{n}\n{p:.1%}", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("Students")
    ax.set_title("Target: three imbalanced classes")
    save_plot(fig, "02_target_distribution")
    return share


def outcome_by_course(df):
    ct = pd.crosstab(df["Course"].map(C.COURSE_NAME), df[C.TARGET])[C.CLASS_ORDER]
    n = ct.sum(axis=1)
    share = ct.div(n, axis=0).sort_values("Dropout")
    table = ct.join(share.add_suffix("_share")).assign(n=n).loc[share.index]
    save_table(table.reset_index(names="course"), "04_course_by_target")
    fig, ax = plt.subplots(figsize=(10, 7.5), layout="constrained")
    stacked_share_barh(ax, share, [f"{c} (n={n[c]})" for c in share.index])
    ax.set_xlabel("Share of students in the course")
    ax.set_title("Outcome depends strongly on the course")
    class_legend(fig)
    save_plot(fig, "03_outcome_by_course")
    return share


def binary_factors(df):
    factors = {
        "Gender": {0: "Female", 1: "Male"},
        "Scholarship holder": {0: "No scholarship", 1: "Scholarship"},
        "Tuition fees up to date": {0: "Fees NOT paid", 1: "Fees paid"},
        "Debtor": {0: "Not debtor", 1: "Debtor"},
        "Daytime/evening attendance": {0: "Evening", 1: "Daytime"},
        "Displaced": {0: "Not displaced", 1: "Displaced"},
    }
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout="constrained")
    for ax, (col, names) in zip(axes.ravel(), factors.items()):
        ct = pd.crosstab(df[col], df[C.TARGET])[C.CLASS_ORDER].reindex(list(names))
        n = ct.sum(axis=1)
        share = ct.div(n, axis=0)
        for value in names:
            rows.append({"column": col, "value": value, "label": names[value], "n": int(n[value]),
                         **{f"{c}_share": share.loc[value, c] for c in C.CLASS_ORDER}})
        stacked_share_barh(ax, share, [f"{names[k]} (n={n[k]})" for k in names])
        ax.set_title(col)
    class_legend(fig)
    fig.suptitle("Context known at enrollment shifts the outcome mix", fontsize=13)
    save_table(pd.DataFrame(rows), "05_binary_factors_by_target")
    save_plot(fig, "04_binary_factors")
    return pd.DataFrame(rows)


def numeric_summary(df):
    rows = []
    for col in C.NUMERIC:
        for cls in C.CLASS_ORDER:
            s = df.loc[df[C.TARGET] == cls, col]
            rows.append({"column": col, "class": cls, "mean": s.mean(), "median": s.median(),
                         "std": s.std(), "q25": s.quantile(0.25), "q75": s.quantile(0.75)})
    save_table(pd.DataFrame(rows), "06_numeric_summary_by_target")


def age_and_channel(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    data = [df.loc[df[C.TARGET] == c, "Age at enrollment"] for c in C.CLASS_ORDER]
    bp = axes[0].boxplot(data, tick_labels=C.CLASS_ORDER, patch_artist=True, showfliers=False,
                         medianprops={"color": "black"})
    for patch, c in zip(bp["boxes"], C.CLASS_ORDER):
        patch.set_facecolor(C.CLASS_COLOR[c])
    axes[0].set_ylabel("Age at enrollment")
    axes[0].set_title("Dropouts are older on average")

    over23 = (df["Application mode"] == 39).map({True: "Over-23 channel", False: "Other channels"})
    share = pd.crosstab(over23, df[C.TARGET], normalize="index")[C.CLASS_ORDER].loc[["Other channels", "Over-23 channel"]]
    n = over23.value_counts()
    stacked_share_barh(axes[1], share, [f"{k} (n={n[k]})" for k in share.index])
    axes[1].set_title("Admission channel 'over 23 years old'")
    class_legend(fig)
    save_plot(fig, "05_age_and_over23_channel")


def approved_units(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, layout="constrained")
    for ax, col, title in zip(axes, [C.SEM1[3], C.SEM2[3]], ["1st semester", "2nd semester"]):
        data = [df.loc[df[C.TARGET] == c, col] for c in C.CLASS_ORDER]
        bp = ax.boxplot(data, tick_labels=C.CLASS_ORDER, patch_artist=True, showfliers=False,
                        medianprops={"color": "black"})
        for patch, c in zip(bp["boxes"], C.CLASS_ORDER):
            patch.set_facecolor(C.CLASS_COLOR[c])
        ax.set_title(f"Approved units - {title}")
    axes[0].set_ylabel("Approved curricular units")
    fig.suptitle("Approved units separate dropouts already after semester 1", fontsize=13)
    save_plot(fig, "06_approved_units_by_semester")

    rng = np.random.default_rng(C.SEED)
    x = df[C.SEM1[3]].to_numpy() + rng.uniform(-0.2, 0.2, len(df))
    y = df[C.SEM2[3]].to_numpy() + rng.uniform(-0.2, 0.2, len(df))
    fig, ax = plt.subplots(figsize=(6.3, 6))
    for c in C.CLASS_ORDER:
        m = (df[C.TARGET] == c).to_numpy()
        ax.scatter(x[m], y[m], s=10, alpha=0.35, color=C.CLASS_COLOR[c], label=c, linewidths=0)
    ax.plot([0, 20], [0, 20], color="grey", lw=1, ls="--")
    ax.set_xlim(-0.6, 16)
    ax.set_ylim(-0.6, 16)
    ax.set_xlabel("Approved units, semester 1")
    ax.set_ylabel("Approved units, semester 2")
    r = df[C.SEM1[3]].corr(df[C.SEM2[3]])
    ax.set_title(f"The two semesters almost repeat each other (r = {r:.2f})")
    leg = ax.legend(markerscale=2.5)
    for h in leg.legend_handles:
        h.set_alpha(1)
    save_plot(fig, "07_sem1_vs_sem2_approved")


def academic_correlation(df):
    cols = [c for c in C.SEM1 + C.SEM2]
    corr = df[cols].corr()
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(corr.loc[a, b]) > 0.70:
                pairs.append({"column_a": a, "column_b": b, "pearson_r": corr.loc[a, b]})
    save_table(pd.DataFrame(pairs).sort_values("pearson_r", ascending=False), "07_academic_correlation_pairs")
    save_table(corr.rename(index=C.short, columns=C.short), "07b_academic_correlation_matrix", index=True)

    labels = [C.short(c) for c in cols]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(cols)), labels, rotation=50, ha="right")
    ax.set_yticks(range(len(cols)), labels)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black", fontweight="bold" if abs(v) > 0.7 else None)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Semester features: strong collinearity (bold: |r| > 0.70)")
    save_plot(fig, "08_academic_correlation_heatmap")
    return pd.DataFrame(pairs)


def univariate_association(df):
    rows = []
    for col in C.ALL_FEATURES:
        if col in C.NUMERIC or col in C.ORDINAL:
            rows.append({"column": col, "group": C.GROUP_OF[col], "measure": "epsilon_squared",
                         "value": epsilon_squared(df[col], df[C.TARGET])})
        else:
            rows.append({"column": col, "group": C.GROUP_OF[col], "measure": "cramers_v",
                         "value": cramers_v(df[col], df[C.TARGET])})
    table = pd.DataFrame(rows).sort_values(["measure", "value"], ascending=[True, False])
    save_table(table, "08_univariate_association")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), layout="constrained")
    groups = list(C.FEATURE_GROUPS)
    palette = dict(zip(groups, plt.get_cmap("tab10").colors))
    for ax, measure, title in zip(axes, ["cramers_v", "epsilon_squared"],
                                  ["Categorical & binary: corrected Cramér's V", "Numeric: Kruskal-Wallis epsilon²"]):
        part = table[table["measure"] == measure].sort_values("value")
        ax.barh([C.short(c) for c in part["column"]], part["value"], color=[palette[g] for g in part["group"]])
        ax.set_title(title)
        ax.set_xlabel("Association with Target")
    handles = [Patch(facecolor=palette[g], label=g) for g in groups]
    fig.legend(handles=handles, loc="outside lower center", ncol=6)
    fig.suptitle("Each column on its own (scales differ between the two panels)", fontsize=13)
    save_plot(fig, "09_univariate_association")
    return table


def group_screening(df):
    """Same linear model on each feature group: which block carries the signal?"""
    y = df[C.TARGET].map(C.CLASS_TO_INT).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    sets = {"Baseline (most frequent class)": None}
    sets.update({f"Only {g}": cols for g, cols in C.FEATURE_GROUPS.items()})
    sets.update({C.TIME_SLICE_LABEL[s]: cols for s, cols in C.TIME_SLICES.items()})
    rows = []
    for name, cols in sets.items():
        if cols is None:
            model, X = DummyClassifier(strategy="most_frequent"), df[["Age at enrollment"]]
        else:
            model = Pipeline([("prep", build_preprocessor(cols, "linear")),
                              ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])
            X = df[cols]
        fold_f1 = []
        for tr, va in cv.split(X, y):
            model.fit(X.iloc[tr], y[tr])
            fold_f1.append(f1_score(y[va], model.predict(X.iloc[va]), average="macro"))
        pred = cross_val_predict(model, X, y, cv=cv)
        per_class = f1_score(y, pred, average=None, labels=[0, 1, 2])
        rows.append({"feature_set": name, "n_columns": 0 if cols is None else len(cols),
                     "macro_f1_mean": np.mean(fold_f1), "macro_f1_std": np.std(fold_f1),
                     **{f"f1_{c}": v for c, v in zip(C.CLASS_ORDER, per_class)}})
    table = pd.DataFrame(rows)
    save_table(table, "09_group_screening")

    plot = table.iloc[1:].sort_values("macro_f1_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(plot["feature_set"], plot["macro_f1_mean"], xerr=plot["macro_f1_std"], color="#0072B2", capsize=3)
    ax.axvline(table.iloc[0]["macro_f1_mean"], color="grey", ls="--", label="most-frequent baseline")
    ax.set_xlabel("macro-F1 (5-fold CV, balanced logistic regression)")
    ax.set_title("Which block of columns carries the signal?")
    ax.legend(loc="lower right")
    save_plot(fig, "10_group_screening")
    return table


def write_findings(quality, share, course_share, factors, pairs, assoc, screening) -> None:
    top_num = assoc[assoc["measure"] == "epsilon_squared"].head(3)["column"].tolist()
    top_cat = assoc[assoc["measure"] == "cramers_v"].head(3)["column"].tolist()
    fees = factors[(factors["column"] == "Tuition fees up to date") & (factors["value"] == 0)].iloc[0]
    sc = screening.set_index("feature_set")["macro_f1_mean"]
    lines = [
        "# EDA findings (auto-generated by `python -m src.eda`)",
        "",
        f"- {quality['rows']} students, {quality['missing_values']} missing values, "
        f"{quality['duplicate_rows']} duplicate rows.",
        "- Class balance: " + ", ".join(f"{c} {share[c]:.1%}" for c in C.CLASS_ORDER)
        + f". Always predicting Graduate gives accuracy {share['Graduate']:.1%} but macro-F1 "
        f"{sc['Baseline (most frequent class)']:.3f}; therefore macro-F1 is the main metric.",
        f"- {quality['no_academic_record_rows']} students have no academic record (all semester fields = 0); "
        f"their labels are mixed (Dropout {quality['no_academic_record_Dropout']}, Enrolled "
        f"{quality['no_academic_record_Enrolled']}, Graduate {quality['no_academic_record_Graduate']}).",
        "- `International` is exactly `Nacionality != Portuguese` (same information twice).",
        f"- Macro-economic columns take only {quality['distinct_values_GDP']} distinct values (one per year).",
        f"- Highest dropout share by course: {course_share['Dropout'].idxmax()} "
        f"({course_share['Dropout'].max():.0%}); lowest: {course_share['Dropout'].idxmin()} "
        f"({course_share['Dropout'].min():.0%}).",
        f"- Students with unpaid tuition fees drop out {fees['Dropout_share']:.0%} of the time (n={fees['n']}).",
        f"- {len(pairs)} pairs of semester features have |r| > 0.70 (strong collinearity).",
        f"- Strongest numeric columns: {', '.join(top_num)}. Strongest categorical: {', '.join(top_cat)}.",
        "- Linear-model screening (macro-F1): " + ", ".join(
            f"{C.TIME_SLICE_LABEL[s]} {sc[C.TIME_SLICE_LABEL[s]]:.3f}" for s in ["S0", "S1", "S2"]) + ".",
    ]
    (C.EDA_DIR / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    C.ensure_dirs()
    df = C.load_raw()

    column_catalog(df)
    quality = data_quality(df)
    column_distributions(df)
    share = target_distribution(df)
    course_share = outcome_by_course(df)
    factors = binary_factors(df)
    numeric_summary(df)
    age_and_channel(df)
    approved_units(df)
    pairs = academic_correlation(df)
    assoc = univariate_association(df)
    screening = group_screening(df)
    write_findings(quality, share, course_share, factors, pairs, assoc, screening)

    print(f"EDA tables -> {C.EDA_TABLES}  ({len(list(C.EDA_TABLES.glob('*.csv')))} files)")
    print(f"EDA plots  -> {C.EDA_PLOTS}  ({len(list(C.EDA_PLOTS.glob('*.png')))} files)")
    print((C.EDA_DIR / "findings.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
