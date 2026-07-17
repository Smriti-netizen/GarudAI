"""Supervised Random Forest: which known attack type an anomalous flow resembles."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from cyber_resilience.config import FEATURE_COLUMNS, MODELS_DIR, get_settings


@dataclass
class ClassifierPrediction:
    predicted_label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClassifierMetrics:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    labels: list[str]
    n_train: int
    n_test: int
    eval_split: str = "held_out_test"
    note: str = (
        "Trained on attack rows only; evaluated on a stratified held-out test split."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AttackClassifier:
    """
    Multi-class Random Forest over CICIDS attack labels.

    Trains on unscaled FEATURE_COLUMNS (tree splits are scale-invariant).
    Only invoked after Detection already flagged a flow as anomalous.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        random_state: int | None = None,
        min_class_count: int = 4,
    ) -> None:
        settings = get_settings()
        self.random_state = (
            random_state if random_state is not None else settings.random_state
        )
        self.min_class_count = min_class_count
        self.feature_columns = list(FEATURE_COLUMNS)
        self.classes_: list[str] = []
        # n_jobs=1 avoids noisy sklearn/joblib thread-config warnings during bulk predict
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced_subsample",
            random_state=self.random_state,
            n_jobs=1,
            max_depth=20,
            min_samples_leaf=2,
        )

    def _feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing[:5]}")
        return df[self.feature_columns].to_numpy(dtype=np.float64)

    def prepare_attack_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        attacks = df[df["is_attack"] == 1].copy()
        if attacks.empty:
            raise ValueError("No attack rows available to train the classifier.")
        attacks["label"] = attacks["label"].astype(str).str.strip()
        counts = attacks["label"].value_counts()
        keep = counts[counts >= self.min_class_count].index
        filtered = attacks[attacks["label"].isin(keep)].copy()
        if filtered.empty:
            raise ValueError(
                f"No attack classes with >= {self.min_class_count} samples."
            )
        return filtered

    def fit(self, df: pd.DataFrame) -> AttackClassifier:
        work = self.prepare_attack_frame(df)
        X = self._feature_matrix(work)
        y = work["label"].to_numpy()
        self.model.fit(X, y)
        self.classes_ = [str(c) for c in self.model.classes_]
        return self

    def fit_eval_split(
        self, df: pd.DataFrame, *, test_size: float = 0.25
    ) -> tuple[AttackClassifier, ClassifierMetrics, pd.DataFrame, pd.DataFrame]:
        work = self.prepare_attack_frame(df)
        train_df, test_df = train_test_split(
            work,
            test_size=test_size,
            stratify=work["label"],
            random_state=self.random_state,
        )
        self.fit(train_df)
        metrics = self.evaluate(test_df)
        return self, metrics, train_df, test_df

    def predict_proba_row(self, features: dict[str, float]) -> ClassifierPrediction:
        row = {c: float(features.get(c, 0.0)) for c in self.feature_columns}
        X = np.array([[row[c] for c in self.feature_columns]], dtype=np.float64)
        return self._prediction_from_proba(self.model.predict_proba(X)[0])

    def predict_proba_frame(self, df: pd.DataFrame) -> list[ClassifierPrediction]:
        """Vectorized predictions for campaign bulk-indexing."""
        X = self._feature_matrix(df)
        proba = self.model.predict_proba(X)
        return [self._prediction_from_proba(row) for row in proba]

    def _prediction_from_proba(self, proba: np.ndarray) -> ClassifierPrediction:
        classes = [str(c) for c in self.model.classes_]
        probs = {cls: float(p) for cls, p in zip(classes, proba)}
        best = max(probs, key=probs.get)
        return ClassifierPrediction(
            predicted_label=best,
            confidence=float(probs[best]),
            probabilities=dict(sorted(probs.items(), key=lambda kv: -kv[1])),
        )

    def evaluate(self, df: pd.DataFrame) -> ClassifierMetrics:
        work = df.copy()
        work["label"] = work["label"].astype(str).str.strip()
        X = self._feature_matrix(work)
        y_true = work["label"].to_numpy()
        y_pred = self.model.predict(X)
        labels = [str(c) for c in self.model.classes_]
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )
        per_class = {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
            if label in report
        }
        cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
        return ClassifierMetrics(
            accuracy=float(accuracy_score(y_true, y_pred)),
            macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            weighted_f1=float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            per_class=per_class,
            confusion_matrix=cm,
            labels=labels,
            n_train=0,
            n_test=len(work),
        )

    def save(self, path: Path | None = None) -> Path:
        settings = get_settings()
        out = path or settings.classifier_path
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_columns": self.feature_columns,
                "classes": self.classes_ or [str(c) for c in self.model.classes_],
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: Path | None = None) -> AttackClassifier:
        settings = get_settings()
        model_path = path or settings.classifier_path
        payload = joblib.load(model_path)
        clf = cls()
        clf.model = payload["model"]
        clf.feature_columns = payload.get("feature_columns", list(FEATURE_COLUMNS))
        clf.classes_ = payload.get("classes", [str(c) for c in clf.model.classes_])
        return clf

    @classmethod
    def try_load(cls, path: Path | None = None) -> AttackClassifier | None:
        settings = get_settings()
        model_path = path or settings.classifier_path
        if not model_path.exists():
            return None
        try:
            return cls.load(model_path)
        except Exception:  # noqa: BLE001
            return None

    def save_metrics(self, metrics: ClassifierMetrics, path: Path | None = None) -> Path:
        settings = get_settings()
        out = path or settings.classifier_metrics_path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
        return out


def ensure_models_dir() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR
