"""Reusable parts of the student-grade study.

Kept in a module rather than pasted into the notebook so the same feature
definitions and the same metric code are used for cross-validation and for the
external test set. A model evaluated two different ways is not evaluated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "G3"

# Everything a school knows before the year starts.
EARLY_FEATURES = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian",
    "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet", "romantic",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

# The same, plus the two grades already earned during the year.
LATE_FEATURES = EARLY_FEATURES + ["G1", "G2"]


def load_students(path: str | "os.PathLike[str]") -> pd.DataFrame:
    """Read one of the UCI files (semicolon separated)."""
    df = pd.read_csv(path, sep=";")
    if TARGET not in df.columns:
        raise ValueError(f"{path} has no {TARGET} column")
    return df


def features_and_target(df: pd.DataFrame, feature_set: str = "early"):
    """Return X, y for 'early' (no prior grades) or 'late' (with G1 and G2)."""
    columns = {"early": EARLY_FEATURES, "late": LATE_FEATURES}[feature_set]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"columns not in the data: {missing}")
    return df[columns].copy(), df[TARGET].astype(float).copy()


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """One-hot the categorical columns, scale the numeric ones."""
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("num", StandardScaler(), numeric),
        ],
        remainder="drop",
    )


def build_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Three estimators on the same preprocessing, plus a do-nothing baseline."""
    pre = make_preprocessor(X)
    return {
        "mean baseline": Pipeline([("pre", "passthrough"), ("model", DummyRegressor(strategy="mean"))]),
        "ridge": Pipeline([("pre", pre), ("model", Ridge(alpha=1.0, random_state=0))]),
        "gradient boosting": Pipeline(
            [
                ("pre", pre),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=400, learning_rate=0.05, max_depth=None,
                        early_stopping=False, random_state=42,
                    ),
                ),
            ]
        ),
    }


def metrics(y_true, y_pred) -> dict[str, float]:
    """The three numbers this project reports, computed one way only."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cross_validate(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """K-fold cross-validation, one row of metrics per fold."""
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(folds.split(X), start=1):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        prediction = model.predict(X.iloc[test_idx])
        row = {"fold": fold, **metrics(y.iloc[test_idx], prediction)}
        rows.append(row)
    return pd.DataFrame(rows)


def predict_from_prior_grade(df: pd.DataFrame) -> np.ndarray:
    """Baseline for the late feature set: assume next grade equals the last one."""
    return df["G2"].astype(float).clip(0, 20).to_numpy()
