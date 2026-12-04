# Report: predicting dropout, enrollment, and graduation

This report describes the code that was run, the numbers it produced, and the places where the study is weaker than it looks. Figures come from `results/` and `eda/`, or from direct counts on `data.csv`. Those two folders are the full run: Python 3.15.2, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, seed 42, 3,539 training rows, 885 holdout rows, and 40 scenarios (all 36 columns, three time slices, and one removal per column). `artifacts/` is recreated by `python run_all.py` and is not part of the repository.

Application mode is a nominal column. Logistic regression and k-NN one-hot encode it. The tree models receive it as a pandas category. Application order is the only ordinal column, on the fixed scale 0 (first choice) through 9 (last). Nothing else goes through `OrdinalEncoder`.

## What the study asks

Each row is one student at a Portuguese polytechnic. The label `Target` is the student's status at the end of the normal length of the course:

| Class | Meaning | Students |
| --- | --- | --- |
| Dropout | Left the programme | 1,421 (32.1%) |
| Enrolled | Still studying. Did not leave, and did not finish on time | 794 (17.9%) |
| Graduate | Finished on time | 2,209 (49.9%) |

There are 4,424 students and 36 input columns. No missing cells and no duplicate rows.

The score used everywhere is **macro-F1**: the average of the three class-wise F1 scores, so the small class counts as much as the large one. Always answering "Graduate" is right on 49.9% of students and scores a macro-F1 of 0.222.

The practical question in the introduction is early warning. The first experiment trains on **all 36 columns**, including every first-semester and second-semester result. The six-model comparison of at enrollment, after semester 1 and after semester 2 is a later round, on the same split and the same frozen settings. Its tables, precision and recall, and the conclusion are in `RESULTS.md`. The exploratory screen is a third, simpler check. Those sets of numbers are not interchangeable.

## How the code is put together

`python run_all.py` runs four steps.

```mermaid
flowchart LR
  raw[data.csv] --> eda[src/eda.py]
  raw --> prep[src/preprocess.py]
  prep --> train[src/train.py]
  train --> eval[src/evaluate.py]
  eda --> edaOut[eda/]
  eval --> resOut[results/]
```

`src/config.py` holds the paths, the seed, the class names, and the column groups. `load_raw()` strips stray spaces and tabs from the header.

### Step 1 — `src/eda.py`

This describes the file. It does not train the six models. The part that can be mistaken for the main result is **group screening**: one balanced logistic regression, ordinary 5-fold cross-validation on **all 4,424 rows**, no tuning, same encoding as the main linear models.

| Feature set | Columns | Macro-F1 |
| --- | ---: | ---: |
| Always "Graduate" | 0 | 0.222 |
| Macroeconomic only | 3 | 0.338 |
| Demographic only | 6 | 0.460 |
| Academic information known at enrollment | 7 | 0.489 |
| Socio-economic only | 8 | 0.495 |
| At enrollment (S0) | 24 | 0.563 |
| Semester 1 only | 6 | 0.618 |
| End of semester 1 (S1 = S0 + semester 1) | 30 | 0.675 |
| Semester 2 only | 6 | 0.661 |
| End of semester 2 (S2 = all columns) | 36 | 0.708 |

Semester results carry more of the label than the enrollment form. Adding semester 1 moves this model from 0.563 to 0.675. Adding semester 2 moves it to 0.708. Semester 2 on its own (0.661) already beats everything known at enrollment (0.563). This is one untuned model. It is not the six-model result.

### Step 2 — `src/preprocess.py`

`clean()` keeps the 36 columns and maps the label to 0, 1, 2. It checks the class counts. It does not add a flag for the empty academic records, and it does not remove them.

One stratified 80/20 split is saved in `artifacts/split.json`. The holdout has 284 dropouts, 159 enrolled, and 442 graduates. Cross-validation and tuning see only the 3,539 training rows. The holdout is scored after fitting, once on all 36 columns and once at each time slice. It is not used for tuning or for choosing a model.

The scenario list has 40 entries: `full`, the three time slices `S0`, `S1` and `S2`, then one scenario per removed column. There is no leave-one-group-out.

### Encoding

Nine columns are unordered codes: application mode, marital status, course, previous qualification, nationality, and both parents' qualification and occupation.

- Logistic regression and k-NN: one-hot encoding. The fitted models have **236 columns**. Numeric columns, binary columns, and application order are standardised. Each one-hot block keeps every level, and logistic regression also has an intercept, so the block is linearly redundant with the intercept. The L2 penalty lets the fit finish. The coefficients are not readable as "the effect of this category." This study never reads them.
- XGBoost and LightGBM: those nine columns are pandas categories. The split can isolate one admission route, or one course, without pretending the codes are a scale.
- Decision tree and random forest: scikit-learn's trees have no categorical split. They receive the same categorical columns and cut the integer codes as numbers. The numeric order of a course code, a parent's occupation, or an application-mode code is an administrative code, not a scale.

**Application order is the only ordinal column.** The file stores the preference rank: 0 is the first choice and 9 is the last, and the encoder is fixed to that scale even when a code is missing from a fold. The observed values are 0, 1, 2, 3, 4, 5, 6, and 9. Code 1 covers 3,026 of 4,424 students (68.4%). Codes 0 and 9 appear once each. After encoding, the rank is the code itself, then linear models standardise it and trees split it as a number.

### Step 3 — `src/train.py`

Hyper-parameters were tuned again on this encoding, with a random search of 25 candidates and 5-fold cross-validation on the training rows (seed 43). The chosen settings are frozen for every column removal.

| Model | Imbalance handling | Chosen settings |
| --- | --- | --- |
| Logistic regression | `class_weight="balanced"` | `C` = 0.625 |
| k-NN | none | 7 neighbors, Manhattan distance, uniform vote |
| Decision tree | `class_weight="balanced"` | depth 8, leaf size 54, entropy |
| Random forest | `balanced_subsample`, 300 trees fixed | depth 20, leaf size 5, `max_features="sqrt"` |
| XGBoost | balanced sample weights | 385 trees, learning rate 0.025, depth 5 |
| LightGBM | `class_weight="balanced"` | 373 trees, learning rate 0.030, 10 leaves, `reg_lambda` = 7.66 |

Evaluation is 5 folds times 3 repeats, 15 scores, the same folds for every model and every scenario (seed 42). `artifacts/cv_scores.csv` has 6 × 40 × 15 = 3,600 rows and no duplicate fold ids.

### Step 4 — `src/evaluate.py`

For a removed column the drop on each fold is

`macro-F1(all columns) − macro-F1(without that column)`.

A positive drop means the model got worse when the column was removed. The same step also writes the time-slice tables: macro-F1, macro-precision, macro-recall, precision and recall of each class, and the paired gain of a later slice over an earlier one. Those numbers are in `RESULTS.md`.

The 95% interval uses the corrected resampled t-test: the variance of the 15 fold scores is multiplied by `(1/15 + 1/4)`. The `1/4` term is the test-set size divided by the train-set size in 5-fold cross-validation. The folds share most of their training students, so 15 scores are not 15 independent experiments. A column is marked significant when that wide interval does not contain 0. There is no correction for repeating the test across 36 columns and 6 models (216 tests).

## What is in the file, before any model

**Empty academic records.** 180 students have every semester field equal to 0. Their labels are mixed: 77 dropout, 28 enrolled, 75 graduate. A graduate with no recorded units is kept, and there is no indicator column.

**A grade of 0 means "no units approved."** In both semesters, the grade is 0 exactly when approved units are 0. Among the 1,421 dropouts, 694 approved at least one second-semester unit, 650 were enrolled in second-semester units and approved none, and 77 had no second-semester enrollment. The median of second-semester approved units is 0 for dropouts, 4 for enrolled, and 6 for graduates. Enrolled sits between the other two on the same axis.

**Semester columns copy each other.** Eleven pairs have absolute correlation above 0.70. Approved units in semester 1 and semester 2 correlate at 0.904. Second-semester approved units and second-semester grade correlate at 0.761.

**Fees.** 528 students are not up to date on tuition. 86.6% of them drop out. Scholarship holders (1,099 students) graduate 76% of the time, against 41% for the others.

**Gender is related to the label inside large courses.** Women are 2,868 students and drop out 25% of the time. Men are 1,556 and drop out 45% of the time. Inside nursing the dropout rate is 13% for women (81 of 617) and 25% for men (37 of 149). Inside daytime management it is 25% for women (54 of 218) and 49% for men (80 of 162).

**Course rates on tiny groups.** Nursing, the lowest dropout share, is 118 of 766 (15%). Biofuel Production Technologies, the highest, is 8 of 12 (67%). `eda/findings.md` quotes 67% and does not say the denominator is 12. The course table does.

**Nationality is stored twice.** `International` is exactly `Nacionality != Portuguese` on every row. 4,314 of 4,424 students are Portuguese. Dropout is 32% for Portuguese students and 29% for the others.

**The three economic columns are a year stamp.** Unemployment, inflation, and GDP take 10 distinct combinations, with between 362 and 571 students in each. Unemployment alone has 10 distinct values, one per combination. GDP alone does too. Inflation has 9, because two cohorts share the value 1.4. The findings file says the macro columns take 10 distinct values. That is true of the combination, of unemployment, and of GDP. It is not true of inflation.

A random split by student puts people from the same year on both sides of every fold. The score is not an estimate for a later year. Leave-one-column-out cannot measure the year stamp either: deleting unemployment leaves GDP, which still identifies the cohort. The screening check that uses only the three macro columns scores 0.338 against a 0.222 baseline. There is a small cohort signal. The main ablation never isolates it.

**The file does not date the fee, debtor, or scholarship flags.** The code places them in the "known at enrollment" block. If they were recorded at the end of the year, they do not belong in an early-warning model.

**Application mode, on its own, is one of the stronger categorical columns** (bias-corrected Cramér's V = 0.221). Code 1 is the first-phase general contingent (1,708 students, 20% dropout, 62% graduate). Code 39 is the "over 23 years old" route (785 students, 55% dropout, 29% graduate, median age 32 against 19 on the other routes). That association is real. What the models do with it, once the other columns are present, is in the ablation below.

## Experiment 1 — six models on all 36 columns

| Model | CV macro-F1 | Corrected 95% interval | Holdout macro-F1 | CV F1, Enrolled | Train macro-F1 |
| --- | ---: | --- | ---: | ---: | ---: |
| LightGBM | 0.729 | 0.705 – 0.754 | 0.686 | 0.551 | 0.877 |
| XGBoost | 0.729 | 0.706 – 0.752 | 0.688 | 0.544 | 0.921 |
| Random forest | 0.716 | 0.680 – 0.751 | 0.709 | 0.516 | 0.883 |
| Logistic regression | 0.715 | 0.690 – 0.739 | 0.689 | 0.525 | 0.765 |
| Decision tree | 0.674 | 0.645 – 0.703 | 0.656 | 0.478 | 0.697 |
| k-NN | 0.631 | 0.612 – 0.651 | 0.616 | 0.362 | 0.726 |

LightGBM has the highest cross-validated mean. The margin over XGBoost is 0.0003. The paired comparison on the same folds:

| Compared with | LightGBM minus this model | Corrected 95% interval | Interval excludes 0 | Folds where LightGBM is ahead |
| --- | ---: | --- | --- | ---: |
| XGBoost | 0.000 | −0.013 – 0.014 | no | 8 of 15 |
| Random forest | 0.013 | −0.005 – 0.032 | no | 12 of 15 |
| Logistic regression | 0.015 | −0.002 – 0.031 | no | 12 of 15 |
| Decision tree | 0.055 | 0.033 – 0.077 | yes | 15 of 15 |
| k-NN | 0.098 | 0.078 – 0.118 | yes | 15 of 15 |

The study can support two statements. LightGBM, XGBoost, the random forest, and logistic regression form a top group; the paired test does not separate them. The decision tree and k-NN are behind LightGBM by a margin the same test does separate.

The holdout, which had no role in choosing the settings, ranks them differently. The random forest scores 0.709. Logistic regression is 0.689, XGBoost 0.688, LightGBM 0.686. One holdout of 885 rows is a noisy ranking. It agrees that the top is a tie, and it does not agree with a story in which LightGBM is clearly first. The corrected interval is an interval for the **mean** of the overlapping folds. It is not a forecast of one future holdout. LightGBM's holdout of 0.686 sits below its interval (0.705–0.754).

Tuning and the reported cross-validation use the same 3,539 students and different folds. The reported cross-validation is not nested. In this run the tuning scores were 0.728, 0.726, 0.717, 0.717, 0.678, and 0.627 for LightGBM, XGBoost, the forest, logistic regression, the tree, and k-NN. Those sit within about 0.01 of the 15-fold means. The search was 25 random draws. Boosting has a larger search space than logistic regression, which only tunes `C`.

### The training scores

LightGBM's average training-fold macro-F1 is 0.877, against 0.729 on the validation folds. The search picked 10 leaves and a strong `reg_lambda` (7.66), so this fit is tighter than an unconstrained booster, and the gap is still 0.147. XGBoost's training score is 0.921 (gap 0.192). The forest's is 0.883 (gap 0.168). The decision tree, limited to depth 8 and 54 samples per leaf, sits at 0.697 against 0.674. Logistic regression's gap is 0.050. There is no early stopping. Nobody has checked whether a smaller model would hold the same validation score.

k-NN's validation macro-F1 of 0.631 is above the 0.222 majority-class score. It is still the weak model. It has no class weights, it votes uniformly among 7 neighbors, and it computes Manhattan distance in the 236-column one-hot space. Its holdout recall on Graduate is 0.914 and its F1 on Enrolled is 0.347. Logistic regression uses the same 236 columns and scores 0.715, so the one-hot encoding is not what separates the top group from k-NN.

### The Enrolled class

On the holdout, the random forest (the highest holdout score) has per-class F1 of 0.749 for Dropout, 0.528 for Enrolled, and 0.851 for Graduate. The counts:

| True class | Predicted Dropout | Predicted Enrolled | Predicted Graduate | Students |
| --- | ---: | ---: | ---: | ---: |
| Dropout | 195 | 54 | 35 | 284 |
| Enrolled | 29 | 94 | 36 | 159 |
| Graduate | 13 | 49 | 380 | 442 |

When the true class is Enrolled, 29 are called dropouts and 36 are called graduates. Precision on Enrolled is 0.48. LightGBM, the cross-validation leader, is weaker on this holdout: Enrolled precision 0.42, recall 0.58, F1 0.485, and of 159 enrolled students it calls 36 dropouts and 31 graduates. Enrolled is the middle of the academic-performance axis, it is the smallest class, and the decision rule is "the class with the highest probability." Nobody tuned that rule for macro-F1 or for catching dropouts.

On this holdout the forest's dropout precision is 0.82 and its recall is 0.69: 195 of 284 dropouts are caught, and 35 dropouts are called graduates. That reading uses all 36 columns, including the academic year.

## Experiment 2 — remove one column at a time

Every model is retrained 36 times, each time with one column missing, on the same 15 folds, with frozen hyper-parameters.

The columns with a positive drop in every model:

| Column removed | Mean drop | Smallest drop | Largest drop | Models whose interval excludes 0 |
| --- | ---: | ---: | ---: | ---: |
| Tuition fees up to date | 0.020 | 0.017 | 0.025 | 6 of 6 |
| 2nd-semester approved units | 0.019 | 0.015 | 0.029 | 5 of 6 |
| Course | 0.007 | 0.002 | 0.014 | 0 of 6 |
| 1st-semester approved units | 0.006 | 0.000 | 0.012 | 1 of 6 (k-NN) |

Across all 216 tests, **13** intervals exclude 0, and all 13 are positive:

- Tuition fees, for every model (drops 0.017 to 0.025).
- Second-semester approved units, for five models. The decision tree's drop is positive and its interval still contains 0.
- First-semester approved units, for k-NN (0.012).
- Second-semester grade, for k-NN (0.012).

Tuition fees and second-semester approved units are the two columns the test and the point estimates agree on. That matches the raw rates: unpaid fees go with an 87% dropout share, and the median of second-semester approved units is 0 for dropouts and 6 for graduates. Course is positive for every model and significant for none.

The significance flag is strict because of the overlap correction. With 216 tests and no multiplicity correction, an isolated flag would be weak. The flags that occurred are concentrated on tuition fees and on approved units, which are also the strongest columns in the univariate table.

### Application mode, after the encoding fix

Removing application mode changes macro-F1 by about 0.001 on average. The six drops are −0.0002 (logistic regression), +0.0013 (k-NN), −0.0002 (decision tree), +0.0016 (random forest), +0.0009 (XGBoost), and +0.0026 (LightGBM). No interval excludes 0. The sign is mixed.

So the correct encoding does not make this column a measurable contributor **once the other 35 columns stay in the model**. The univariate association is still there (V = 0.221, and the over-23 route drops out at 55%). Age, course, and the academic columns already move the prediction. Leave-one-column-out cannot see a fact that the remaining columns can replace. It also cannot see what the decision tree and the random forest fail to use, because those two still split the application-mode code as a number. XGBoost and LightGBM do get a real categorical split, and their drops are still under 0.003.

Application order, the one ordinal column, has a mean drop of 0.0005. That is what a column that equals 1 for 68% of students looks like under this test.

### What a near-zero drop means

A drop near zero means: with the other 35 columns still present, deleting this one did not move the score. It does not mean the column is unrelated to the label.

| Column | Association with the label, on its own | Mean drop when removed |
| --- | --- | ---: |
| Tuition fees up to date | Cramér's V 0.431 | +0.020 |
| 2nd-semester approved units | epsilon-squared 0.428 | +0.019 |
| Scholarship holder | Cramér's V 0.304 | +0.002 |
| Course | Cramér's V 0.244 | +0.007 |
| Debtor | Cramér's V 0.241 | +0.001 |
| Gender | Cramér's V 0.229 | +0.001 |
| Application mode | Cramér's V 0.221 | +0.001 |
| 2nd-semester grade | epsilon-squared 0.314 | +0.003 |

Scholarship, debtor, gender, grade, and application mode are related to the outcome on their own. Removing any one of them does not hurt, because a stand-in remains: fees stand in for debtor, approved units stand in for grade (correlation 0.76, and grade is 0 whenever approved units are 0), and age plus course plus the academic columns carry much of what gender, scholarship, and application mode capture.

The decision tree makes unused columns obvious. With depth 8 and a minimum leaf of 54 it has 50 leaves. For application mode and application order the drop stays within about 0.001.

k-NN is the model that most often moves when a high-cardinality column is removed. Father's qualification has 34 levels. The average drop across models is pulled around by k-NN's distance in the 236-column space. That average should not be read as "parental education hurts LightGBM."

## What the project measured, and what it did not

Measured, on this encoding:

- Six models, all 36 columns, repeated 5-fold cross-validation on the training 80%, and one holdout.
- The same protocol with each column removed, hyper-parameters held fixed.
- The same six models at enrollment, after semester 1, and after semester 2, with precision and recall on the cross-validation and on the holdout. The conclusion is in `RESULTS.md`.
- A separate untuned logistic-regression screen of column groups and of the three time slices, on all rows.
- The always-Graduate rule, in that screen (macro-F1 0.222) and, with precision and recall, in the time-slice baseline table.

Still not measured:

- Removing a whole group, or removing both members of a correlated pair.
- A split that holds out a future cohort.
- A categorical split for the decision tree and the random forest. Those two still cut application mode as an integer.

`src/compare_published.py` is not part of `run_all.py` and was not run. It reads `artifacts/perm_importance.csv` and `artifacts/oof_predictions.csv`, which `src/train.py` does not write. Its SMOTE path also interpolates the integer codes of nationality, occupation, and course.

Two smaller code issues, neither of which moves the main tables:

- The group-screening standard deviation uses NumPy's default, which divides by 5 rather than by 4. The error bars in `eda/plots/10_group_screening.png` are slightly too narrow. The means are unaffected.
- `src/train.py` hides user warnings, future warnings, and convergence warnings, and the cross-validation cache key ignores the preprocessor code. This run used a new cache (`full_46d8cc43`) because the tuned settings changed. A later edit that keeps the same settings can reuse old fold scores. Deleting `artifacts/cv_cache` and `artifacts/best_params.json` is what forces a clean rerun.

## Conclusions the numbers will support

1. With all 36 columns, four models land in a band the study cannot split: LightGBM and XGBoost at 0.729, the random forest at 0.716, logistic regression at 0.715. The holdout puts the forest first, at 0.709, and the other three between 0.686 and 0.689. The decision tree (0.674) and k-NN (0.631) are behind. All six beat the 0.222 majority-class score.

2. The class the models fail on is Enrolled. The best holdout F1 on that class is the forest's 0.528, with precision 0.48. LightGBM's holdout F1 on Enrolled is 0.485. Enrolled is the middle of the same academic scale that separates dropouts from graduates.

3. The column removals that survive the corrected interval are tuition fees (all six models, about 0.02 macro-F1) and second-semester approved units (five models, about 0.02). Course is a smaller, consistent, non-significant drop (mean 0.007).

4. Application mode is now encoded as a category for the linear models and for XGBoost and LightGBM, and application order is the only ordinal column. Removing application mode still changes macro-F1 by about 0.001, and no model's interval excludes 0. The over-23 route's 55% dropout rate is real on its own. The other columns already carry that signal for these models. The decision tree and the random forest still do not have a categorical split, so their near-zero drop does not test a proper categorical encoding.

5. Most other columns look unimportant under leave-one-column-out because the file is full of copies: the two semesters, grade and approved units, debtor and fees, nationality and the international flag, and the three year-level economic figures.

6. The 0.73 result is the late prediction. The six models were then scored at enrollment, after semester 1 and after semester 2, with precision and recall, on the same folds. The conclusion of that round is in `RESULTS.md`. In short, the four stronger models move from about 0.57–0.59 macro-F1 at enrollment to about 0.68–0.70 after semester 1 and about 0.72–0.73 after semester 2. Macro-precision and macro-recall move with macro-F1. Most of the gain, including most of the gain in dropout recall, arrives with the first semester. The untuned logistic screen (0.563, 0.675, 0.708) has the same shape.

7. Seventy-five students labeled Graduate have no academic record at all, course percentages at the extreme come from groups as small as 12, and the evaluation never holds out a later cohort even though GDP or unemployment by itself identifies the cohort. Those are limits on how far the 0.73 figure travels.
