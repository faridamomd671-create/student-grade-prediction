# Predicting student final grades: how much is just the last grade?

**Question.** How well can a student's final grade be predicted from what a school
knows, and how much of that prediction is simply "students who did well before
keep doing well"?

**Short answer:** without prior grades, a model explains about a quarter of the
variation inside one course and much less in a course it has never seen. With
prior grades, a model adds nothing: copying the second-period grade beats both
fitted models, in the same course and out of it.

## Data

| | |
|---|---|
| Dataset | *Student Performance*, UCI Machine Learning Repository, ID 320 |
| Authors | Paulo Cortez and Alice Silva (2006) |
| Collected | Two Portuguese secondary schools, 2005-2006 |
| Files | `student-por.csv` (649 students, Portuguese), `student-mat.csv` (395 students, mathematics) |
| Target | `G3`, the final grade, 0-20 |
| License | CC BY 4.0 |

Citation: P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School
Student Performance*, Proceedings of the 5th FUture BUsiness TEChnology
Conference, 2006. The CSVs are committed in `data/`, so the notebooks run offline.

## What is here

```
notebooks/01_data_preparation.ipynb   download, checks, SQL description
notebooks/02_modeling.ipynb           two feature sets, three models, evaluation
src/grade_model.py                    feature lists, preprocessing, metrics (shared)
sql/eda_queries.sql                   the descriptive questions, as named SQL
results/metrics.json                  every number in this README
outputs/                              four charts
```

## How to run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab     # 01, then 02
```

## Method

1. **Two feature sets, deliberately.**
   - `early`: demographics, family background, study habits, absences. No grades.
   - `late`: the same plus `G1` and `G2`.
   The difference between them is the answer to the question.
2. **Three models per set**: a do-nothing mean baseline, ridge regression, and
   gradient boosting, on identical preprocessing (one-hot for categoricals,
   standardisation for numerics) and identical folds.
3. **Two evaluations.**
   - 5-fold cross-validation inside the Portuguese course (649 rows).
   - Train on the Portuguese course, test on the mathematics course (395 rows),
     which the model never sees. This is the honest one.
4. **A fourth baseline** for the late set: predict that the final grade equals
   `G2`. Any model that uses `G1`/`G2` has to beat it, or it is decoration.
5. **No tuning on the test set.** Hyperparameters were fixed before the external
   test ran; nothing was selected by looking at the held-out course.

## Results

Cross-validation inside the Portuguese course (mean over 5 folds, grade points):

| Feature set | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| early | ridge | **2.75** | 2.00 | 0.248 |
| early | gradient boosting | 2.81 | 2.13 | 0.221 |
| early | mean baseline | 3.21 | 2.41 | -0.013 |
| late | copy G2 (baseline) | **1.29** | 0.77 | 0.837 |
| late | ridge | 1.30 | 0.84 | 0.837 |
| late | gradient boosting | 1.40 | 0.94 | 0.805 |

Train on the Portuguese course, test on the mathematics course:

| Feature set | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| early | gradient boosting | **4.22** | 3.02 | 0.148 |
| early | ridge | 4.62 | 3.30 | -0.018 |
| early | mean baseline | 4.81 | 3.56 | -0.106 |
| late | copy G2 (baseline) | **2.01** | 0.96 | 0.808 |
| late | ridge | 2.12 | 1.17 | 0.786 |
| late | gradient boosting | 2.19 | 1.39 | 0.771 |

## Three findings

**1. Background data alone is weak, and travels badly.** Without grades, the best
model reaches R² 0.248 and RMSE 2.75 inside the course it was trained on (against
3.21 for always predicting the mean). On the mathematics course it drops to
RMSE 4.22 and R² 0.148. Family background, study habits and absences carry some
signal, but not much, and less of it survives a change of course.

**2. Prior grades beat every fitted model.** Copying `G2` scores RMSE 1.29 in
course and 2.01 out of course, better than ridge (1.30 / 2.12) and gradient
boosting (1.40 / 2.19). On this dataset, the most defensible predictor is not a
model at all: it is persistence. Any claim that a fitted model "predicts student
performance" has to answer why it does not beat yesterday's grade.

**3. The model's importance ranking confirms it.** Permutation importance on the
held-out course puts `G2` first by a wide margin (+2.98 RMSE when shuffled), then
`absences` (+0.37); every other feature moves the error by less than 0.1 grade
points. The model has learned that grades are sticky, not why.

## Limitations

- **Small and old.** 649 and 395 students, two schools, 2005-2006 Portugal. This
  is a teaching dataset, not evidence about schools today or elsewhere.
- **No causal claim.** Nothing here says what would raise a grade. Absences
  correlate with lower grades; forcing attendance is not implied by that.
- **The target is bounded.** `G3` runs 0-20 and clusters above the pass mark, so
  errors are compressed near the top and RMSE flatters every model.
- **Course shift is real.** The mathematics course has a lower mean and more
  failing students, which is exactly why the external test is the interesting one.
- **No tuning.** Deliberately: with 649 rows, tuning on the test set would have
  bought a nicer table and a worse claim.

## Charts

![RMSE by model](outputs/rmse_by_model.png)
![Predicted vs actual](outputs/predicted_vs_actual.png)
![Feature importance](outputs/feature_importance.png)
![Grade distribution](outputs/grade_distribution.png)
