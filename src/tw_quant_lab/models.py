"""Transparent model factories for later walk-forward experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ModelName = Literal["logistic", "hist_gradient_boosting"]


@dataclass(frozen=True)
class WalkForwardResult:
    scores: pd.DataFrame
    folds: pd.DataFrame
    coefficients: pd.DataFrame


def make_classifier(name: ModelName, random_state: int = 42) -> object:
    """Return a fresh estimator; callers must fit it inside each training window."""
    if name == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=3,
            max_iter=150,
            l2_regularization=1.0,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model: {name}")


def walk_forward_predict(
    panel: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    target_column: str,
    model_name: ModelName,
    benchmark: str,
    min_train_dates: int = 504,
    prediction_window_dates: int = 63,
    purge_dates: int = 6,
    random_state: int = 42,
) -> WalkForwardResult:
    """Fit a fresh model on each purged expanding window and return daily probabilities."""
    required = {"date", "symbol", target_column, *feature_columns}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"Missing walk-forward columns: {sorted(missing)}")
    if min_train_dates < 20 or prediction_window_dates < 1 or purge_dates < 1:
        raise ValueError("Walk-forward window sizes are invalid")

    research = panel.loc[panel["symbol"].ne(benchmark)].copy()
    research["date"] = pd.to_datetime(research["date"])
    research = research.replace([np.inf, -np.inf], np.nan)
    dates = pd.DatetimeIndex(research["date"].drop_duplicates().sort_values())
    first_prediction = min_train_dates + purge_dates
    if first_prediction >= len(dates):
        raise ValueError("Not enough dates for the requested walk-forward design")

    score_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    coefficient_rows: list[dict[str, object]] = []
    fold_id = 0
    prediction_start = first_prediction

    while prediction_start < len(dates):
        train_end = prediction_start - purge_dates
        train_dates = dates[:train_end]
        prediction_dates = dates[
            prediction_start : prediction_start + prediction_window_dates
        ]
        train = research.loc[research["date"].isin(train_dates)].dropna(
            subset=[*feature_columns, target_column]
        )
        predict = research.loc[research["date"].isin(prediction_dates)].dropna(
            subset=list(feature_columns)
        )
        if train.empty or predict.empty:
            raise ValueError(f"Fold {fold_id} has no usable train or prediction rows")
        if train[target_column].nunique() < 2:
            raise ValueError(f"Fold {fold_id} training target has only one class")

        classifier = make_classifier(model_name, random_state=random_state + fold_id)
        classifier.fit(train.loc[:, feature_columns], train[target_column].astype(int))
        probability = classifier.predict_proba(predict.loc[:, feature_columns])[:, 1]
        score_rows.append(
            pd.DataFrame(
                {
                    "date": predict["date"].to_numpy(),
                    "symbol": predict["symbol"].to_numpy(),
                    "score": probability,
                    "fold": fold_id,
                }
            )
        )

        diagnostics = predict.dropna(subset=[target_column])
        diagnostic_probability = probability[predict[target_column].notna().to_numpy()]
        diagnostic_target = diagnostics[target_column].astype(int).to_numpy()
        roc_auc = (
            float(roc_auc_score(diagnostic_target, diagnostic_probability))
            if len(np.unique(diagnostic_target)) == 2
            else np.nan
        )
        fold_rows.append(
            {
                "fold": fold_id,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "prediction_start": prediction_dates[0],
                "prediction_end": prediction_dates[-1],
                "train_rows": len(train),
                "prediction_rows": len(predict),
                "train_positive_rate": float(train[target_column].astype(float).mean()),
                "accuracy": float(
                    accuracy_score(diagnostic_target, diagnostic_probability >= 0.5)
                ),
                "roc_auc": roc_auc,
                "brier_score": float(
                    brier_score_loss(diagnostic_target, diagnostic_probability)
                ),
            }
        )

        if model_name == "logistic":
            model = classifier.named_steps["model"]
            for feature, coefficient in zip(feature_columns, model.coef_[0], strict=True):
                coefficient_rows.append(
                    {"fold": fold_id, "feature": feature, "coefficient": coefficient}
                )
        fold_id += 1
        prediction_start += prediction_window_dates

    long_scores = pd.concat(score_rows, ignore_index=True)
    scores = long_scores.pivot(index="date", columns="symbol", values="score").sort_index()
    return WalkForwardResult(
        scores=scores,
        folds=pd.DataFrame(fold_rows),
        coefficients=pd.DataFrame(coefficient_rows),
    )
