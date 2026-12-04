# Predicting Student Dropout and Academic Success

A reproducible machine-learning project that predicts, for every student of a
Portuguese polytechnic institute, whether they will **drop out**, **still be
enrolled** or **graduate** at the end of the normal duration of their degree.

| Task | What it asks | Where the answer is |
| --- | --- | --- |
| 1 | Train several different models that predict the label | `src/train.py`, [results/summary.md](results/summary.md), section "All 36 columns" |
| 2 | Ablation study: how important is each column, for every model and over all models | `src/preprocess.py` (scenarios), `src/evaluate.py`, [results/summary.md](results/summary.md), section "Leave-one-column-out" |
| 3 | Same models at enrollment, after semester 1 and after semester 2, with precision and recall | `src/train.py`, `src/evaluate.py`, [results/summary.md](results/summary.md), section "Time slices", conclusion in [RESULTS.md](RESULTS.md) |
| 4 | Analysis of the problem, results, comparison and conclusions | [REPORT.md](REPORT.md), [RESULTS.md](RESULTS.md) |

---

## 1. The problem in plain words

The institute wants to spot students at risk **early**, while there is still
time to help them. Each row of `data.csv` is one student, described by 36
columns: demographics, family background, money matters, how they were
admitted, and how many courses they passed in the first two semesters.

The label `Target` has three values:

| Value | Meaning | Share |
| --- | --- | --- |
| Dropout | Left the programme (switching course or school also counts) | 32.1% (1421) |
| Enrolled | Still studying after the normal duration. Not dropped out, not graduated on time | 17.9% (794) |
| Graduate | Finished on time | 49.9% (2209) |

The columns become known at three moments, called **time slices**:

| Slice | Moment | Columns |
| --- | --- | --- |
| S0 | at enrollment | 24 (demographic, socio-economic, macro-economic, admission data) |
| S1 | end of 1st semester | S0 + 6 first-semester columns = 30 |
| S2 | end of 2nd semester | all 36 |

**Main metric: macro-F1.** It is the average F1 of the three classes, so every
class counts equally. Accuracy would be misleading here: always answering
"Graduate" already gives about 50% accuracy, yet it finds none of the
students at risk. That rule scores a macro-F1 of only 0.222.

Dataset: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
*Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine
Learning Repository. <https://doi.org/10.24432/C5MC89>. The file `data.csv`
is that public release (4,424 rows, semicolon-separated) and is licensed
CC BY 4.0. Cite the DOI above if you reuse it.

---

## 2. Headline results

Cross-validated macro-F1 on all 36 columns uses 5 folds x 3 repeats on 80% of
the data. The 95% confidence interval includes a correction for the overlap
between CV training sets. The holdout is the remaining 20%, used only once.
The full tables are in [results/summary.md](results/summary.md).

| Model | CV macro-F1 (95% CI) | Holdout macro-F1 | F1 Enrolled (CV) |
| --- | --- | --- | --- |
| LightGBM | **0.729** (0.705 - 0.754) | 0.686 | 0.551 |
| XGBoost | 0.729 (0.706 - 0.752) | 0.688 | 0.544 |
| Random Forest | 0.716 (0.680 - 0.751) | 0.709 | 0.516 |
| Logistic Regression | 0.715 (0.690 - 0.739) | 0.689 | 0.525 |
| Decision Tree | 0.674 (0.645 - 0.703) | 0.656 | 0.478 |
| k-NN | 0.631 (0.612 - 0.651) | 0.616 | 0.362 |

LightGBM has the highest CV mean, tied with XGBoost at 0.729. The paired test
separates it from the decision tree and from k-NN. It does not separate it
from XGBoost, the random forest, or logistic regression. On the holdout the
random forest is ahead (0.709).

The same models, with the same frozen settings, scored at three moments.
Macro-precision and macro-recall are in [RESULTS.md](RESULTS.md), with the
conclusion. Cross-validated macro-F1:

| Model | At enrollment | After semester 1 | After semester 2 |
| --- | ---: | ---: | ---: |
| LightGBM | 0.591 | 0.702 | 0.729 |
| XGBoost | 0.594 | 0.694 | 0.729 |
| Random Forest | 0.570 | 0.680 | 0.716 |
| Logistic Regression | 0.575 | 0.678 | 0.715 |
| Decision Tree | 0.525 | 0.632 | 0.674 |
| k-NN | 0.499 | 0.585 | 0.631 |

Most of the gain arrives with the first-semester results. Precision and
recall rise together. Dropout recall improves at semester 1 and then barely
moves. The written conclusion is in [RESULTS.md](RESULTS.md).

Leave-one-column-out, mean drop over the six models (positive means the
column helped):

| Column | Mean drop |
| --- | --- |
| Tuition fees up to date | +0.020 |
| 2nd-semester approved units | +0.019 |
| Course | +0.007 |
| 1st-semester approved units | +0.006 |

Those four have a positive drop for every model. The corrected interval
excludes 0 for tuition fees in all six models, and for 2nd-semester approved
units in five. Removing any other single column changes macro-F1 by about
0.003 or less, because the same information is still present in the columns
that remain. Application mode, now a true category, is in that second group
(mean drop +0.001).

---

## 3. Project structure

```
GATE/
├── data.csv                 UCI file (4424 students, ';'-separated, CC BY 4.0)
├── requirements.txt         pinned dependencies
├── run_all.py               runs the 4 steps in order
├── README.md                this file
├── REPORT.md                analysis, limits, and conclusions
├── RESULTS.md               the numbers, including the time-slice conclusion
├── notebook.ipynb           original EDA notebook (Bulgarian)
├── playground.ipynb         side notebook: unfinished units (not a result)
├── experiments/
│   └── unfinished_units.py  same side question, as a script
├── src/
│   ├── config.py            paths, seed, column groups, time slices
│   ├── eda.py               step 1  -> eda/
│   ├── preprocess.py        step 2  -> artifacts/ (clean data, split, scenarios)
│   ├── train.py             step 3  -> artifacts/ (scores, predictions, models)
│   ├── evaluate.py          step 4  -> results/
│   └── compare_published.py not part of run_all.py; was not run
├── eda/                     tables/, plots/, findings.md   (committed)
├── results/                 tables/, plots/, summary.md    (committed)
└── artifacts/               models, cache, split           (git-ignored)
```

```mermaid
flowchart LR
  dataCsv[data.csv] --> eda[src/eda.py] --> edaDir[eda folder]
  dataCsv --> prep[src/preprocess.py] --> art1["artifacts: clean data, split, 40 scenarios"]
  art1 --> train[src/train.py] --> art2["artifacts: CV scores, holdout predictions, models"]
  art2 --> evalS[src/evaluate.py] --> resDir[results folder]
```

---

## 4. Setup

The project was developed with Python 3.15 in a conda environment named `gate`.

```bash
conda activate gate
pip install -r requirements.txt
```

---

## 5. How to run

The whole pipeline is one command, run from the project root:

```bash
python run_all.py            # full run, about 10 minutes on a 20-core laptop
python run_all.py --quick    # smoke test, about 2 minutes (3-fold CV, no tuning)
```

You can also run each step on its own:

| Step | Command | Time (full) | What it does |
| --- | --- | --- | --- |
| 1 | `python -m src.eda` | ~10 s | EDA tables and plots in `eda/` |
| 2 | `python -m src.preprocess` | ~1 s | cleaning, 80/20 split, 40 scenarios |
| 3 | `python -m src.train` | several minutes | tuning, 6 models x 40 scenarios x 15 folds, holdout at each time slice |
| 4 | `python -m src.evaluate` | ~10 s | result tables, plots and `results/summary.md` |

Useful options for `src.train`:

```bash
python -m src.train --models XGBoost,LightGBM          # only some models
python -m src.train --scenarios time_slice             # full set plus S0, S1, S2
python -m src.train --scenarios loco                   # full set plus leave-one-column-out
python -m src.train --n-jobs 4                          # limit CPU usage
```

Training results are cached per (model, scenario), so an interrupted run
continues where it stopped. To force a fresh run, delete `artifacts/`.

---

## 6. Method in short

### Preprocessing (`src/preprocess.py`)
- **Nominal columns** (application mode, marital status, course, previous
  qualification, nationality, both parents' qualification and occupation)
  are never passed through `OrdinalEncoder`.
  - Logistic regression and k-NN: one-hot encoding. Numeric columns, binary
    columns and the ordinal column are standardised.
  - Decision tree, random forest, XGBoost and LightGBM: the nominal columns
    are converted to pandas categories. XGBoost is fit with
    `enable_categorical=True`. LightGBM is given those column names as
    `categorical_feature`. Nothing is scaled. Scikit-learn's decision tree
    and random forest have no categorical split, so they still cut those
    integer codes as numbers.
- **Application order** is the only ordinal column. Every model gets
  `OrdinalEncoder` on the fixed scale 0 (first choice) through 9 (last).
- Transformers are fitted **inside each CV fold**, so validation data never
  leaks into training.
- One stratified 80/20 split is made with seed 42. The 20% holdout is
  scored only after fitting, once for all 36 columns and once for each time
  slice. It is not used for tuning or for choosing a model.

### Models (`src/train.py`)
Logistic regression, k-NN, a decision tree, a random forest, XGBoost and
LightGBM. There is no dummy model.

- Class imbalance is handled with `class_weight="balanced"`. XGBoost gets
  balanced sample weights instead. k-NN has no weighting option.
- Hyper-parameters are tuned once, on the full feature set, with a small
  randomized search of 25 candidates and 5-fold CV. They are then **frozen**
  for the time slices and the ablation, so any score change comes from the
  columns, not from re-tuning.

### Scenarios (40 in total)

| Type | Count | Question it answers |
| --- | --- | --- |
| `reference` | 1 | Score with all 36 columns |
| `time_slice` | 3 | What changes from at enrollment, to after semester 1, to after semester 2? |
| `loco` | 36 | Leave-one-column-out: what is lost if this single column is removed? |

The time slices use the column lists in `src/config.py` (`TIME_SLICES`). S0 is the 24 enrollment columns. S1 adds the six first-semester columns (30). S2 is all 36. Each later slice keeps the earlier columns. Hyper-parameters stay frozen at the values tuned on all 36 columns, and the encoding rules do not change. For these three scenarios the reported metrics are macro-F1, macro-precision, macro-recall, and precision, recall and F1 of each class. The paired gain is the later slice minus the earlier slice on the same fold. The conclusion is in [RESULTS.md](RESULTS.md).

**Protocol.** All scenarios use the same 15 CV folds, so every comparison is
paired, fold by fold.

For a removed column the drop is

`drop = macro-F1(all columns) - macro-F1(without this column)`.

A positive drop means the removed column helped. A drop is marked significant
when its corrected 95% CI excludes 0.

For a time slice the gain is

`gain = metric(later slice) - metric(earlier slice)`.

A positive gain means the later moment scored higher. The metrics are
macro-F1, macro-precision, macro-recall, and the precision and recall of
each class.

---

## 7. What the output folders contain

### `eda/`

| File | Content |
| --- | --- |
| `findings.md` | the key EDA facts in 10 lines |
| `tables/01_column_catalog.csv` | every column: group, time slice, type, range |
| `tables/02_data_quality.csv` | missing values, duplicates, the 180 empty academic records, duplicated information, rare levels |
| `tables/03`-`06` | target balance, outcome by course, binary factors, numeric summaries per class |
| `tables/07_academic_correlation_pairs.csv` | semester columns with abs(r) > 0.70 |
| `tables/08_univariate_association.csv` | Cramér's V (categorical) and epsilon² (numeric) for each column vs the target |
| `tables/09_group_screening.csv` | macro-F1 of a logistic regression trained on each group of columns |
| `plots/01`-`10` | one figure per analysis, named like the tables |

### `results/`

| File | Content |
| --- | --- |
| `summary.md` | headline tables for the full feature set and the ablation |
| `tables/01_model_comparison_cv.csv` | CV metrics per model with corrected CI, all 36 columns |
| `tables/02_model_comparison_holdout.csv` | holdout metrics for the final models |
| `tables/03_pairwise_vs_best_model.csv` | is the best model significantly better? |
| `tables/04_overfitting_gap.csv` | training vs validation score |
| `tables/05_per_class_report_holdout.csv` | precision, recall and F1 per class |
| `tables/ablation_per_model/ablation_<model>.csv` | per model: drop, CI and significance for every removed column |
| `tables/07_ablation_all_models_long.csv` | the same for all models in one file |
| `tables/08_ablation_summary_loco.csv` | mean drop, mean rank, top-5 count and sign per column |
| `tables/09_time_slice_cv.csv` | CV macro-F1, macro-precision, macro-recall and per-class scores at S0, S1, S2 |
| `tables/10_time_slice_per_class_cv.csv` | per-class precision, recall and F1 with corrected intervals |
| `tables/11_time_slice_holdout.csv` | holdout scores at each time slice, including precision and recall |
| `tables/12_time_slice_per_class_holdout.csv` | holdout precision, recall and F1 per class |
| `tables/13_time_slice_paired_gains.csv` | later slice minus earlier slice, with corrected intervals |
| `tables/14_time_slice_baseline.csv` | always predicting Graduate, which does not depend on the slice |
| `plots/01`-`05` | model comparison, per-class F1, overfitting, confusion matrices, ROC/PR |
| `plots/09_time_slice_macro_f1.png` | macro-F1 at the three moments; dots are the holdout |
| `plots/10_time_slice_macro_precision_recall.png` | macro-precision and macro-recall |
| `plots/11_time_slice_recall.png` | recall of Dropout, Enrolled and Graduate |
| `plots/12_time_slice_precision.png` | precision of Dropout, Enrolled and Graduate |
| `plots/07_ablation_loco_heatmap.png` | drop per column and per model |
| `plots/08_ablation_loco_aggregated.png` | mean drop over models |
| `plots/ablation_per_model/` | `loco_<model>.png` for each model |

### How to read the key plots
- **`07_ablation_loco_heatmap.png`** has one row per column and one column
  per model. Red means the model got worse without that column, so the
  column helps. White means the column makes no difference. Blue means the
  model was slightly better without it.
- **`ablation_per_model/loco_<model>.png`**: orange bars are drops whose 95%
  CI excludes 0. Grey bars are within noise.

---

## 8. Reproducibility

- A single seed (`SEED = 42` in `src/config.py`) controls the split, the CV
  folds, the tuning and every model.
- Library versions are pinned in `requirements.txt`. A full run also writes
  them, with the tuned hyper-parameters, to `artifacts/run_info.json`.
- `eda/` and `results/` in this repository are the output of that full run
  (5 folds × 3 repeats, 40 scenarios, 3,539 training rows, 885 holdout rows).
  They can be read without retraining.
- `artifacts/` is git-ignored. It holds the cleaned table, the split, the CV
  cache, the fitted models and the prediction files. Delete it to force a
  clean rerun. `python run_all.py` rebuilds it, then rewrites `eda/` and
  `results/`.

## 9. What is not part of the reported scores

Three files sit next to the pipeline and do not feed `results/`.

| File | What it is |
| --- | --- |
| `notebook.ipynb` | The original exploratory notebook, written in Bulgarian. It reads `data.csv` from the project root. The reproducible EDA is `python -m src.eda`. |
| `playground.ipynb` and `experiments/unfinished_units.py` | A side question: does `enrolled − credited − approved` in one semester, on its own, separate the three classes? The script prints the checks. `--save` writes CSVs under `experiments/out/`, which is git-ignored. |
| `src/compare_published.py` | A sketch for comparing this study with Realinho et al. (2022) and Martins et al. (2023). It is not called by `run_all.py` and was not run. It expects `artifacts/perm_importance.csv` and `artifacts/oof_predictions.csv`, which `src/train.py` does not write. |

`REPORT.md` is the long reading of the full run, including where the study is
weaker than the headline number. `RESULTS.md` is the shorter results note.
The auto-generated table dump is `results/summary.md`. `eda/findings.md` is
the short EDA list written by `src/eda.py`.
