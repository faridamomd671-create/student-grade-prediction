# Predicting student final grades

I built this to see how much of a student's final grade can actually be predicted
from what a school already knows about them, and how much of it is just the
students who did well before doing well again.

The data is *Student Performance* from the UCI Machine Learning Repository
(dataset 320, Cortez and Silva, 2006). It covers two Portuguese secondary schools
in 2005-2006: 649 students in a Portuguese language course and 395 in a
mathematics course, with 33 columns each on demographics, family background,
study habits, absences and three grades. Both CSVs are committed in `data/`, so
the notebooks run without downloading anything.

## What is in here

- `notebooks/01_data_preparation.ipynb` - loads both files, checks them (shape,
  missing values, duplicated students), then runs the descriptive questions in
  `sql/eda_queries.sql` through DuckDB.
- `notebooks/02_modeling.ipynb` - the two feature sets, the three models,
  cross-validation in the Portuguese course, the mathematics course as a
  held-out test, permutation importance, and the four charts.
- `src/grade_model.py` - the feature lists, the preprocessing and the metric
  code, shared by the notebook.
- `sql/eda_queries.sql` - the descriptive questions, as SQL.
- `results/metrics.json` - every number in this README.
- `outputs/` - the four charts.

## How to run it

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run notebook 01 and then notebook 02, top to bottom.

## What I did

1. Split the features in two on purpose. `early` is what a school knows at the
   start of the year: demographics, family background, study habits, absences.
   `late` is the same plus `G1` and `G2`, the two grades already earned during the
   year. The gap between the two is the question.
2. Fit three models on each set: a mean baseline that predicts nothing, a ridge
   regression, and a gradient boosting model, all on the same preprocessing
   (one-hot for the categorical columns, standardised numeric columns) and the
   same folds.
3. Evaluate twice: 5-fold cross-validation inside the Portuguese course, then
   train on all 649 Portuguese students and test on the 395 mathematics students,
   who the models never see.
4. Add a fourth baseline for the late set: predict that the final grade equals
   `G2`. Any model that uses `G1` and `G2` has to beat that, or it is only
   decoration.
5. Fix the hyperparameters before the external test runs, so nothing is chosen by
   looking at the held-out course.

## What I found

**Without grades the model is weak, and it gets worse on a new course.** Inside
the Portuguese course the best model reaches RMSE 2.75 and R2 0.248, against 3.21
for always predicting the mean. On the mathematics course it drops to RMSE 4.22
and R2 0.148, and the ridge model there is no better than predicting the mean
(R2 -0.018). Family background, study habits and absences carry some signal, but
not much, and less of it survives a change of course.

**Prior grades beat every fitted model.** Copying `G2` scores RMSE 1.29 inside
the course and 2.01 out of it, better than ridge (1.30 and 2.12) and gradient
boosting (1.40 and 2.19). On this dataset the most defensible predictor is not a
model at all, it is persistence. Any claim that a fitted model predicts student
performance has to explain why it does not beat the last grade.

**The importance ranking says the same thing.** Permutation importance on the
held-out course puts `G2` first by a wide margin: shuffling that column adds 2.98
grade points to the error. `absences` comes second at 0.37, and every other
column moves the error by less than 0.1. The model has learned that grades are
sticky, not why.

## The numbers

Cross-validation inside the Portuguese course, mean over 5 folds, in grade
points:

| Feature set | Model | RMSE | MAE | R2 |
|---|---|---|---|---|
| early | ridge | 2.75 | 2.00 | 0.248 |
| early | gradient boosting | 2.81 | 2.13 | 0.221 |
| early | mean baseline | 3.21 | 2.41 | -0.013 |
| late | copy G2 (baseline) | 1.29 | 0.77 | 0.837 |
| late | ridge | 1.30 | 0.84 | 0.837 |
| late | gradient boosting | 1.40 | 0.94 | 0.805 |

Train on the Portuguese course, test on the mathematics course:

| Feature set | Model | RMSE | MAE | R2 |
|---|---|---|---|---|
| early | gradient boosting | 4.22 | 3.02 | 0.148 |
| early | ridge | 4.62 | 3.30 | -0.018 |
| early | mean baseline | 4.81 | 3.56 | -0.106 |
| late | copy G2 (baseline) | 2.01 | 0.96 | 0.808 |
| late | ridge | 2.12 | 1.17 | 0.786 |
| late | gradient boosting | 2.19 | 1.39 | 0.771 |

![RMSE by model](outputs/rmse_by_model.png)
![Predicted vs actual](outputs/predicted_vs_actual.png)
![Feature importance](outputs/feature_importance.png)
![Grade distribution](outputs/grade_distribution.png)

## What does not work well

- The dataset is small and old. 649 and 395 students, two schools, 2005-2006 in
  Portugal. It is a teaching dataset, not evidence about schools today or
  anywhere else.
- Nothing here is causal. The numbers say which columns move with the final
  grade, not what would raise it. Absences correlate with lower grades, and that
  does not mean forcing attendance would help.
- The target is bounded at 0-20 and clusters above the pass mark, so the errors
  are squeezed near the top and RMSE flatters every model.
- The mathematics course has a lower mean and more failing students than the
  Portuguese one, which is exactly why the external test is the interesting
  number and also why it is a harder question than the cross-validation.
- The external test is a single split between two courses. A different pair of
  courses could give a different answer.
- No tuning at all. With 649 rows, tuning on the test set would have bought a
  nicer table and a worse claim.
