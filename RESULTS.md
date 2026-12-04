# Results

This file summarizes the experiments that were actually run. The numbers come from `results/summary.md`, `results/tables/`, and `eda/`. The longer discussion is in `REPORT.md`.

The run is the full pipeline: 5-fold cross-validation repeated 3 times (15 folds) on 3,539 training rows, one 885-row holdout, six models, and 40 feature sets. Seed 42. Nominal columns, including application mode, are one-hot for logistic regression and k-NN and pandas categories for the tree models. Application order is the only ordinal column (0 = first choice, 9 = last).

The latest round uses that same setup to compare three moments: at enrollment, after semester 1, and after semester 2. It reports precision and recall as well as macro-F1. The conclusion is at the end of this file.

## Data

Source: Realinho, Vieira Martins, Machado, and Baptista (2021), *Predict Students' Dropout and Academic Success*, UCI. File: `data.csv`, semicolon-separated.

| Item | Value |
| --- | --- |
| Rows | 4,424 students, one row each |
| Input columns | 36 |
| Missing values | 0 |
| Duplicate rows | 0 |

The label `Target` is the status at the end of the normal length of the course:

| Class | Students | Share |
| --- | ---: | ---: |
| Dropout | 1,421 | 32.1% |
| Enrolled | 794 | 17.9% |
| Graduate | 2,209 | 49.9% |

Enrolled means the student had not left and had not finished on time. Always predicting Graduate scores accuracy 49.9% and macro-F1 **0.222**. Macro-F1 is the score used below, because it gives the small class the same weight as the large one.

The columns fall into six groups. The first four are treated as known at enrollment. The semester columns are known only after that semester.

| Group | Columns | Examples |
| --- | ---: | --- |
| Demographic | 6 | age, gender, marital status, nationality |
| Socio-economic | 8 | parents' education and occupation, debtor, tuition fees, scholarship |
| Macroeconomic | 3 | unemployment, inflation, GDP |
| Academic at enrollment | 7 | application mode, application order, course, admission grade |
| Semester 1 | 6 | enrolled, approved, grade, evaluations |
| Semester 2 | 6 | the same six fields for the second semester |

Facts that matter when reading the scores:

- 180 students have every semester field equal to 0. Their labels are mixed: 77 dropout, 28 enrolled, 75 graduate. They were kept.
- A grade of 0 means no unit was approved, not a mark of 0. The median of second-semester approved units is 0 for dropouts, 4 for enrolled, and 6 for graduates.
- 11 semester-column pairs have absolute correlation above 0.70. Approved units in the two semesters correlate at 0.90. Second-semester approved units and second-semester grade correlate at 0.76.
- 528 students are behind on tuition. 87% of them drop out.
- `International` is an exact copy of "nationality is not Portuguese."
- Unemployment, inflation, and GDP together take 10 distinct values, one combination per cohort of a few hundred students.

## Experiments

Three checks were run. They answer different questions.

**1. Column-group screen** (`src/eda.py`). One untuned balanced logistic regression, ordinary 5-fold cross-validation on all 4,424 rows. This was the first comparison of "at enrollment" with "after semester 1" and "after semester 2." The six-model comparison of those same moments is the next round, below.

| Feature set | Columns | Macro-F1 |
| --- | ---: | ---: |
| Always "Graduate" | 0 | 0.222 |
| Macroeconomic only | 3 | 0.338 |
| Demographic only | 6 | 0.460 |
| Academic at enrollment only | 7 | 0.489 |
| Socio-economic only | 8 | 0.495 |
| At enrollment (24 columns) | 24 | 0.563 |
| Semester 1 only | 6 | 0.618 |
| End of semester 1 | 30 | 0.675 |
| Semester 2 only | 6 | 0.661 |
| All 36 columns | 36 | 0.708 |

Most of the gain over the enrollment form appears when first-semester results are added (0.563 to 0.675). Semester 2 on its own (0.661) already beats everything known at enrollment.

**2. Six models on all 36 columns** (`src/train.py`, `src/evaluate.py`). Logistic regression, k-NN, a decision tree, a random forest, XGBoost, and LightGBM. Hyper-parameters were tuned with 25 random draws on the training rows only, then frozen. The 15 evaluation folds use a different shuffle from the tuning folds. The holdout was not used for tuning or for choosing the model.

| Model | CV macro-F1 | Corrected 95% interval | Holdout macro-F1 | CV F1 on Enrolled |
| --- | ---: | --- | ---: | ---: |
| LightGBM | 0.729 | 0.705 – 0.754 | 0.686 | 0.551 |
| XGBoost | 0.729 | 0.706 – 0.752 | 0.688 | 0.544 |
| Random forest | 0.716 | 0.680 – 0.751 | 0.709 | 0.516 |
| Logistic regression | 0.715 | 0.690 – 0.739 | 0.689 | 0.525 |
| Decision tree | 0.674 | 0.645 – 0.703 | 0.656 | 0.478 |
| k-NN | 0.631 | 0.612 – 0.651 | 0.616 | 0.362 |

LightGBM has the highest cross-validated mean. The gap to XGBoost is 0.0003, and the paired test on the same folds does not separate LightGBM from XGBoost, the random forest, or logistic regression. It does separate LightGBM from the decision tree (difference 0.055) and from k-NN (difference 0.098). On the holdout the random forest is first, at 0.709, and LightGBM is 0.686. Enrolled is the weak class for every model.

Training-fold macro-F1 is 0.877 for LightGBM, 0.921 for XGBoost, and 0.883 for the forest, against validation scores near 0.72. The tree and logistic regression stay close to their validation scores (gaps 0.023 and 0.050).

**3. Leave-one-column-out ablation.** Described in the next section. The holdout was not repeated for each removed column. Ablation scores are cross-validation only.

## What the ablation shows

For each of the 36 columns, every model was retrained without that column, on the same 15 folds, with the same hyper-parameters. The drop is

`macro-F1(all 36 columns) − macro-F1(without this column)`.

A positive drop means the column was helping. An interval is the corrected 95% interval for that paired difference. It is wide on purpose, because the folds share most of their training students. "Significant" below means that interval excludes 0. There were 216 such tests (36 columns × 6 models) and no correction for repeating the test.

### Columns that move the score

| Column removed | Mean drop | Range across models | Significant for |
| --- | ---: | --- | --- |
| Tuition fees up to date | +0.020 | +0.017 to +0.025 | all 6 models |
| 2nd-semester approved units | +0.019 | +0.015 to +0.029 | 5 of 6 models |
| Course | +0.007 | +0.002 to +0.014 | no model |
| 1st-semester approved units | +0.006 | +0.000 to +0.012 | k-NN only |

These four are positive for every model. Tuition fees is the clearest result: every model loses about 0.02 macro-F1 without it, and every corrected interval excludes 0. That matches the raw rate, 87% dropout among the 528 students who are behind on fees.

Second-semester approved units are next. Every model loses between 0.015 and 0.029. The interval excludes 0 for five models. The decision tree's drop is positive and its interval still contains 0. k-NN loses the most (0.029).

Course helps every model by a smaller amount (0.002 to 0.014). No interval excludes 0. First-semester approved units help every model as well, but only k-NN's interval excludes 0.

Of the 216 tests, 13 intervals exclude 0, and all 13 are positive: the six tuition-fee tests, five second-semester-approved tests, k-NN's first-semester-approved test, and k-NN's second-semester-grade test (drop 0.012).

### Columns that do not move the score

Every other column changes mean macro-F1 by about 0.003 or less. That includes scholarship (mean drop +0.002), debtor (+0.001), gender (+0.001), application mode (+0.001), application order (+0.0005), age, admission grade, both parents' education and occupation, nationality, and the three economic figures.

A drop near zero means the other 35 columns already carry the same signal. It does not mean the column is unrelated to the label. On its own, the strongest associations are tuition fees (Cramér's V 0.43), second-semester approved units (epsilon-squared 0.43), scholarship (V 0.30), second-semester grade (epsilon-squared 0.31), course (V 0.24), debtor (V 0.24), gender (V 0.23), and application mode (V 0.22). Scholarship, debtor, gender, grade, and application mode still look almost unused in the ablation because a substitute remains:

- Debtor overlaps the tuition-fee flag.
- Grade is 0 exactly when approved units are 0, and the two second-semester columns correlate at 0.76.
- The two semesters correlate at about 0.90 on approved units, so removing semester 1 leaves semester 2.
- Nationality and `International` are the same fact stored twice.
- Unemployment and GDP each take a different value in each of the 10 cohorts, so removing one leaves the other.
- Application mode's over-23 route has a 55% dropout rate, but age and course remain in the model. Application order equals 1 for 68% of students.

The per-model tables are in `results/tables/ablation_per_model/`. The long table is `results/tables/07_ablation_all_models_long.csv`. The ranking above is `results/tables/08_ablation_summary_loco.csv`.

## Round 2 — at enrollment, after semester 1, after semester 2

This round asks the early-warning question with the same six models, the same frozen hyper-parameters, the same 15 folds, and the same preprocessing as the round above. The only change is which columns the model may see. Each later moment keeps the earlier columns.

| Slice | Moment | Columns |
| --- | --- | --- |
| S0 | At enrollment | 24 |
| S1 | After semester 1 | 30, the enrollment columns plus the six first-semester fields |
| S2 | After semester 2 | 36, all columns |

The predicted class is the one with the highest probability. Precision, recall and F1 are computed for Dropout, Enrolled and Graduate. Macro-precision, macro-recall and macro-F1 are the unweighted means of those three class scores. Macro-F1 is the mean of the three F1 scores. It is not the harmonic mean of macro-precision and macro-recall. Macro-recall is the same number as balanced accuracy.

A gain is the later slice minus the earlier slice on the same fold. Positive means the later moment scored higher. The interval is the same corrected 95% interval as in the ablation. It is not adjusted for the number of models and metrics. The tables below quote three decimals. The full intervals are in `results/tables/09_time_slice_cv.csv` through `results/tables/14_time_slice_baseline.csv`, and in `results/summary.md`.

S2 is the same 36 columns as the previous "full" scenario. The largest absolute difference in macro-F1, on any model and any fold, is 0. The holdout predictions are identical. The "after semester 2" numbers are the previous all-columns experiment, with precision and recall added.

Hyper-parameters were chosen on all 36 columns and then frozen, including at enrollment. Fee, debtor and scholarship stay in the enrollment block, because that is where this project groups them. The file does not say when those flags were recorded.

Always predicting Graduate does not use the time slice. Its macro-F1 is 0.222, its macro-precision is 0.166, and its macro-recall is 0.333. Dropout precision and dropout recall are 0, because the rule never predicts Dropout.

### Cross-validation

| Model | Moment | Macro-F1 | Corrected 95% interval | Macro-precision | Macro-recall |
| --- | --- | ---: | --- | ---: | ---: |
| LightGBM | At enrollment | 0.591 | 0.570 – 0.612 | 0.593 | 0.598 |
| LightGBM | After semester 1 | 0.702 | 0.678 – 0.725 | 0.703 | 0.706 |
| LightGBM | After semester 2 | 0.729 | 0.705 – 0.754 | 0.730 | 0.734 |
| XGBoost | At enrollment | 0.594 | 0.572 – 0.616 | 0.594 | 0.598 |
| XGBoost | After semester 1 | 0.694 | 0.670 – 0.719 | 0.697 | 0.696 |
| XGBoost | After semester 2 | 0.729 | 0.706 – 0.752 | 0.731 | 0.731 |
| Random forest | At enrollment | 0.570 | 0.548 – 0.592 | 0.572 | 0.569 |
| Random forest | After semester 1 | 0.680 | 0.655 – 0.705 | 0.685 | 0.677 |
| Random forest | After semester 2 | 0.716 | 0.680 – 0.751 | 0.724 | 0.713 |
| Logistic regression | At enrollment | 0.575 | 0.557 – 0.593 | 0.581 | 0.585 |
| Logistic regression | After semester 1 | 0.678 | 0.655 – 0.701 | 0.683 | 0.685 |
| Logistic regression | After semester 2 | 0.715 | 0.690 – 0.739 | 0.717 | 0.721 |
| Decision tree | At enrollment | 0.525 | 0.500 – 0.550 | 0.544 | 0.533 |
| Decision tree | After semester 1 | 0.632 | 0.603 – 0.661 | 0.641 | 0.640 |
| Decision tree | After semester 2 | 0.674 | 0.645 – 0.703 | 0.689 | 0.684 |
| k-NN | At enrollment | 0.499 | 0.471 – 0.526 | 0.518 | 0.499 |
| k-NN | After semester 1 | 0.585 | 0.560 – 0.609 | 0.621 | 0.578 |
| k-NN | After semester 2 | 0.631 | 0.612 – 0.651 | 0.674 | 0.620 |

For LightGBM, XGBoost, the random forest, logistic regression and the decision tree, macro-precision and macro-recall stay within about 0.02 of each other at every moment. The gain is not a trade of precision against recall. k-NN is the exception: at the end of semester 2 its macro-precision is 0.674 and its macro-recall is 0.620, because it still calls most students Graduate (Graduate recall 0.919) and rarely calls a student Enrolled (Enrolled recall 0.290).

Precision and recall of each class, cross-validated mean:

| Model | Moment | P Dropout | R Dropout | P Enrolled | R Enrolled | P Graduate | R Graduate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | At enrollment | 0.669 | 0.624 | 0.360 | 0.480 | 0.749 | 0.691 |
| LightGBM | After semester 1 | 0.809 | 0.721 | 0.468 | 0.575 | 0.832 | 0.822 |
| LightGBM | After semester 2 | 0.835 | 0.749 | 0.503 | 0.610 | 0.853 | 0.842 |
| XGBoost | At enrollment | 0.663 | 0.626 | 0.374 | 0.458 | 0.745 | 0.711 |
| XGBoost | After semester 1 | 0.808 | 0.717 | 0.463 | 0.544 | 0.821 | 0.828 |
| XGBoost | After semester 2 | 0.842 | 0.748 | 0.509 | 0.586 | 0.844 | 0.858 |
| Random forest | At enrollment | 0.632 | 0.636 | 0.367 | 0.343 | 0.717 | 0.729 |
| Random forest | After semester 1 | 0.805 | 0.718 | 0.448 | 0.471 | 0.803 | 0.843 |
| Random forest | After semester 2 | 0.852 | 0.728 | 0.498 | 0.537 | 0.822 | 0.874 |
| Logistic regression | At enrollment | 0.669 | 0.592 | 0.330 | 0.502 | 0.746 | 0.659 |
| Logistic regression | After semester 1 | 0.801 | 0.699 | 0.417 | 0.565 | 0.830 | 0.791 |
| Logistic regression | After semester 2 | 0.830 | 0.736 | 0.464 | 0.605 | 0.856 | 0.824 |
| Decision tree | At enrollment | 0.651 | 0.546 | 0.263 | 0.452 | 0.719 | 0.601 |
| Decision tree | After semester 1 | 0.754 | 0.651 | 0.357 | 0.533 | 0.813 | 0.737 |
| Decision tree | After semester 2 | 0.844 | 0.669 | 0.393 | 0.614 | 0.830 | 0.770 |
| k-NN | At enrollment | 0.615 | 0.532 | 0.300 | 0.171 | 0.640 | 0.793 |
| k-NN | After semester 1 | 0.771 | 0.616 | 0.400 | 0.230 | 0.693 | 0.887 |
| k-NN | After semester 2 | 0.817 | 0.651 | 0.485 | 0.290 | 0.722 | 0.919 |

### Paired gains

Macro-F1. Every model is ahead on all 15 folds, and every corrected interval excludes 0.

| Model | After semester 1, minus enrollment | Interval | After semester 2, minus semester 1 | Interval | After semester 2, minus enrollment | Interval |
| --- | ---: | --- | ---: | --- | ---: | --- |
| LightGBM | 0.110 | 0.095 – 0.126 | 0.028 | 0.014 – 0.042 | 0.138 | 0.125 – 0.151 |
| XGBoost | 0.100 | 0.085 – 0.115 | 0.034 | 0.019 – 0.050 | 0.135 | 0.115 – 0.155 |
| Random forest | 0.110 | 0.089 – 0.131 | 0.036 | 0.014 – 0.058 | 0.146 | 0.111 – 0.181 |
| Logistic regression | 0.104 | 0.085 – 0.123 | 0.036 | 0.017 – 0.055 | 0.140 | 0.113 – 0.166 |
| Decision tree | 0.107 | 0.073 – 0.141 | 0.042 | 0.019 – 0.065 | 0.149 | 0.112 – 0.186 |
| k-NN | 0.086 | 0.061 – 0.112 | 0.047 | 0.030 – 0.064 | 0.133 | 0.106 – 0.160 |

The same pattern holds for macro-precision and for macro-recall: every model, every contrast, the interval excludes 0. From enrollment to the end of semester 1 the macro-precision gain is 0.097 to 0.113 and the macro-recall gain is 0.079 to 0.108. From semester 1 to semester 2 those gains are 0.027 to 0.053 and 0.028 to 0.044.

Dropout precision and dropout recall are the early-warning reading. Precision is the share of dropout alarms that are right. Recall is the share of eventual dropouts the model catches.

| Model | Dropout precision, semester 1 minus enrollment | Interval | Dropout recall, semester 1 minus enrollment | Interval |
| --- | ---: | --- | ---: | ---: |
| LightGBM | 0.141 | 0.116 – 0.166 | 0.097 | 0.062 – 0.133 |
| XGBoost | 0.144 | 0.114 – 0.175 | 0.091 | 0.061 – 0.120 |
| Random forest | 0.173 | 0.130 – 0.217 | 0.082 | 0.044 – 0.120 |
| Logistic regression | 0.133 | 0.097 – 0.169 | 0.107 | 0.073 – 0.140 |
| Decision tree | 0.103 | 0.054 – 0.152 | 0.105 | 0.000 – 0.210 |
| k-NN | 0.155 | 0.117 – 0.194 | 0.084 | 0.055 – 0.112 |

The first semester raises dropout precision for every model, by about 0.10 to 0.17. It raises dropout recall for every model as well. The decision tree's recall interval starts at 0.000 once it is rounded to three decimals, and the tree is ahead on 13 of 15 folds. The other five intervals sit clearly above 0.

From semester 1 to semester 2, dropout precision still rises for every model (gains 0.025 to 0.090, and every interval excludes 0). Dropout recall does not. LightGBM gains 0.028 (0.001 – 0.056), XGBoost 0.030 (0.014 – 0.046), logistic regression 0.036 (0.004 – 0.069) and k-NN 0.035 (0.010 – 0.061). The random forest gains 0.011 and the interval is −0.017 – 0.038 (ahead on 8 of 15 folds). The decision tree gains 0.018 and the interval is −0.068 – 0.103 (ahead on 7 of 15 folds).

### Holdout

Each model was refit on the training rows with that slice's columns and scored once on the 885 holdout rows. The holdout was not used to tune, to choose a model, or to choose a slice.

| Model | Moment | Macro-F1 | Macro-precision | Macro-recall | P Dropout | R Dropout | P Enrolled | R Enrolled | P Graduate | R Graduate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | At enrollment | 0.554 | 0.560 | 0.561 | 0.656 | 0.585 | 0.308 | 0.465 | 0.714 | 0.633 |
| LightGBM | After semester 1 | 0.667 | 0.669 | 0.674 | 0.772 | 0.690 | 0.406 | 0.553 | 0.831 | 0.778 |
| LightGBM | After semester 2 | 0.686 | 0.689 | 0.693 | 0.791 | 0.694 | 0.418 | 0.579 | 0.858 | 0.808 |
| XGBoost | At enrollment | 0.555 | 0.559 | 0.563 | 0.640 | 0.581 | 0.323 | 0.465 | 0.714 | 0.643 |
| XGBoost | After semester 1 | 0.672 | 0.676 | 0.678 | 0.785 | 0.680 | 0.413 | 0.553 | 0.831 | 0.801 |
| XGBoost | After semester 2 | 0.688 | 0.692 | 0.695 | 0.797 | 0.690 | 0.427 | 0.572 | 0.852 | 0.821 |
| Random forest | At enrollment | 0.550 | 0.550 | 0.551 | 0.612 | 0.634 | 0.331 | 0.327 | 0.705 | 0.692 |
| Random forest | After semester 1 | 0.660 | 0.662 | 0.660 | 0.757 | 0.680 | 0.414 | 0.472 | 0.815 | 0.828 |
| Random forest | After semester 2 | 0.709 | 0.714 | 0.713 | 0.823 | 0.687 | 0.477 | 0.591 | 0.843 | 0.860 |
| Logistic regression | At enrollment | 0.555 | 0.567 | 0.568 | 0.684 | 0.588 | 0.305 | 0.522 | 0.710 | 0.593 |
| Logistic regression | After semester 1 | 0.659 | 0.666 | 0.668 | 0.785 | 0.680 | 0.383 | 0.566 | 0.829 | 0.758 |
| Logistic regression | After semester 2 | 0.689 | 0.696 | 0.701 | 0.812 | 0.683 | 0.417 | 0.635 | 0.859 | 0.785 |
| Decision tree | At enrollment | 0.517 | 0.536 | 0.528 | 0.647 | 0.535 | 0.265 | 0.484 | 0.696 | 0.566 |
| Decision tree | After semester 1 | 0.620 | 0.652 | 0.633 | 0.816 | 0.592 | 0.319 | 0.610 | 0.821 | 0.697 |
| Decision tree | After semester 2 | 0.656 | 0.672 | 0.663 | 0.840 | 0.665 | 0.363 | 0.566 | 0.813 | 0.758 |
| k-NN | At enrollment | 0.504 | 0.523 | 0.501 | 0.594 | 0.500 | 0.333 | 0.214 | 0.642 | 0.790 |
| k-NN | After semester 1 | 0.580 | 0.612 | 0.574 | 0.763 | 0.602 | 0.378 | 0.233 | 0.696 | 0.887 |
| k-NN | After semester 2 | 0.616 | 0.650 | 0.606 | 0.808 | 0.609 | 0.420 | 0.296 | 0.723 | 0.914 |

The holdout repeats the two steps. For the four stronger models, macro-F1 is about 0.55 at enrollment, about 0.66 to 0.67 after semester 1, and about 0.69 to 0.71 after semester 2. Dropout recall on this holdout moves at semester 1 (LightGBM 0.585 to 0.690, the forest 0.634 to 0.680) and then almost stops (LightGBM 0.694, the forest 0.687). Dropout precision keeps rising. The forest's extra holdout macro-F1 at semester 2, from 0.660 to 0.709, comes with Enrolled recall moving from 0.472 to 0.591, not with a better catch of dropouts.

The earlier untuned logistic screen, on all 4,424 rows, scored 0.563, 0.675 and 0.708 at the three moments. Logistic regression in this round scores 0.575, 0.678 and 0.715. The steps are the same size. The six-model result does not change that shape. It puts the best cross-validated scores at 0.594, 0.702 and 0.729.

Figures: `results/plots/09_time_slice_macro_f1.png`, `10_time_slice_macro_precision_recall.png`, `11_time_slice_recall.png`, `12_time_slice_precision.png`.

## What these experiments do not show

- The ablation never removes a whole group. A column can be important and still show a drop near zero when a copy of it remains.
- The holdout was not repeated for each removed column. It does not confirm each ablation drop.
- The decision tree and the random forest still split nominal codes, including application mode, as numbers. XGBoost and LightGBM treat those columns as categories.
- The models were not tuned again at enrollment or after semester 1. The settings are the ones chosen on all 36 columns.
- The file does not date the fee, debtor or scholarship flags, and the split does not hold out a later cohort.
- The predicted class is still the highest probability. Nothing in this round chooses a threshold to catch more dropouts.

## Conclusion

At enrollment the six models already beat always answering Graduate. The four stronger ones land at a cross-validated macro-F1 of 0.570 to 0.594, against 0.222 for that rule, with macro-precision and macro-recall both near 0.57 to 0.60. A dropout call at that moment is right about two thirds of the time and catches about 60% of the students who eventually leave. Enrolled precision is about 0.33 to 0.37. That is a real signal, and it is a blunt one.

The prediction changes when the first-semester results arrive. Macro-F1 rises by about 0.10 for every model except k-NN, whose gain is 0.086, and the corrected interval excludes 0 in every case, on all 15 folds. Macro-precision and macro-recall rise by about the same amount, so the models are not buying recall by spending precision, or the reverse. Dropout precision rises by about 0.10 to 0.17, to around 0.80 for the stronger models. Dropout recall rises by about 0.08 to 0.11, to around 0.70. On the holdout the same step appears: macro-F1 moves from about 0.55 to about 0.66, and LightGBM's dropout recall moves from 0.585 to 0.690.

The second semester adds a further 0.03 to 0.05 of macro-F1. That gain is smaller, and it is consistent: every model, all 15 folds, and the interval excludes 0. It is not a second large improvement in catching dropouts. Dropout precision still rises. Dropout recall's further gain is about 0.03 for LightGBM, XGBoost, logistic regression and k-NN, and the interval does not exclude 0 for the random forest or the decision tree. On the holdout, dropout recall is almost flat from semester 1 to semester 2. The forest's holdout macro-F1 does jump, from 0.660 to 0.709, and that jump shows up in the Enrolled class, not in a better net for dropouts.

Enrolled remains the weak class at every moment. Even after semester 2, its cross-validated precision is about 0.50 for the best models and its F1 stays near 0.55. k-NN's recall on that class never reaches 0.30.

For an early warning, semester 1 is the moment that changes the decision. Most of the gain from the enrollment form to the full academic record is already present then: about 0.10 of a total gain of about 0.14 in macro-F1. The enrollment score already includes the tuition-fee flag, which the ablation found worth about 0.02 macro-F1 when removed from the full model. The semester-1 step is much larger than that, so it is the semester record, not the fee flag, that moves the score. Waiting for semester 2 still improves the overall classification by a small, reliable amount, and it mostly improves precision and the separation of Enrolled from Graduate. It should not be described as a better search for dropouts.

Two limits sit on the enrollment number. The hyper-parameters were chosen with both semesters visible. Logistic regression, which only tunes one penalty, tracks the older untuned screen (0.563, 0.675, 0.708 against 0.575, 0.678, 0.715), so the size of the steps is not an artifact of the boosting settings. The fee, debtor and scholarship flags are treated as known at enrollment because that is the project's grouping. If they were recorded later, the enrollment score is too high, and this round cannot see that. The evaluation also never holds out a later year, even though unemployment or GDP identifies the cohort. Those limits do not change the order of the three moments. They limit how far the 0.59 figure, and the 0.73 figure, travel beyond this file.
