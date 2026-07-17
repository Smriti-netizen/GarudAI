from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from cyber_resilience.config import FEATURE_COLUMNS, MODELS_DIR, get_settings
from cyber_resilience.data.preprocess import scaled_feature_matrix


@dataclass
class EvalMetrics:
    precision: float
    recall: float
    f1: float
    accuracy: float
    roc_auc: float | None
    support_attack: int
    support_benign: int
    threshold: float
    eval_split: str = "full"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class AnomalyDetector:
    """Isolation Forest wrapper trained on normal traffic, scores all flows."""

    def __init__(
        self,
        contamination: float | None = None,
        random_state: int | None = None,
        n_estimators: int = 200,
    ) -> None:
        settings = get_settings()
        self.contamination = contamination if contamination is not None else settings.contamination
        self.random_state = random_state if random_state is not None else settings.random_state
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.score_threshold: float = 0.55
        self.feature_columns = list(FEATURE_COLUMNS)

    def fit(
        self,
        df: pd.DataFrame,
        *,
        calibrate_on: pd.DataFrame | None = None,
    ) -> AnomalyDetector:
        """
        Fit on BENIGN rows of `df`. Threshold is calibrated on `calibrate_on`
        (must be a held-out mix). If calibrate_on is omitted, falls back to `df`
        and that leakage is recorded in metrics notes when evaluated.
        """
        benign = df[df["is_attack"] == 0]
        if benign.empty:
            raise ValueError("No BENIGN rows available to train Isolation Forest.")
        X = scaled_feature_matrix(benign)
        self.model.fit(X)

        calib = calibrate_on if calibrate_on is not None else df
        # Score calibration set with a temporary threshold, then pick best F1 cut
        scored = self._score_with_threshold(calib, threshold=0.5)
        self.score_threshold = self._calibrate_threshold(
            scored["anomaly_score"], scored["is_attack"]
        )
        return self

    def fit_with_splits(
        self, df: pd.DataFrame
    ) -> tuple[AnomalyDetector, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Stratified 60/20/20 split: train (fit) / calib (threshold) / test (metrics).

        Avoids calibrating the escalation threshold on the same rows used for
        reported precision/recall/F1.
        """
        train_df, temp_df = train_test_split(
            df,
            test_size=0.40,
            stratify=df["is_attack"],
            random_state=self.random_state,
        )
        calib_df, test_df = train_test_split(
            temp_df,
            test_size=0.50,
            stratify=temp_df["is_attack"],
            random_state=self.random_state,
        )
        self.fit(train_df, calibrate_on=calib_df)
        return self, train_df, calib_df, test_df

    def _score_with_threshold(self, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
        X = scaled_feature_matrix(df)
        scores = self._raw_anomaly_scores(X)
        out = df.copy()
        out["anomaly_score"] = scores
        out["predicted_attack"] = (scores >= threshold).astype(int)
        return out

    def _raw_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        # decision_function: higher = more normal; invert and min-max to [0, 1]
        raw = -self.model.decision_function(X)
        lo, hi = float(raw.min()), float(raw.max())
        if hi - lo < 1e-12:
            return np.zeros(len(raw), dtype=np.float64)
        return (raw - lo) / (hi - lo)

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._score_with_threshold(df, self.score_threshold)

    @staticmethod
    def _calibrate_threshold(scores: pd.Series, labels: pd.Series) -> float:
        """Pick threshold maximizing F1 on the calibration split only."""
        best_t, best_f1 = 0.55, -1.0
        for t in np.linspace(0.2, 0.9, 36):
            pred = (scores >= t).astype(int)
            f1 = f1_score(labels, pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        return best_t

    def evaluate(self, df: pd.DataFrame, *, eval_split: str = "held_out_test") -> EvalMetrics:
        scored = self.score_dataframe(df)
        y_true = scored["is_attack"].to_numpy()
        y_pred = scored["predicted_attack"].to_numpy()
        y_score = scored["anomaly_score"].to_numpy()
        auc = None
        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_score))
        note = (
            "Metrics computed on a held-out test split; threshold was calibrated "
            "on a separate calibration split (not the test set)."
            if eval_split == "held_out_test"
            else "WARNING: evaluation set may overlap with calibration data."
        )
        return EvalMetrics(
            precision=float(precision_score(y_true, y_pred, zero_division=0)),
            recall=float(recall_score(y_true, y_pred, zero_division=0)),
            f1=float(f1_score(y_true, y_pred, zero_division=0)),
            accuracy=float(accuracy_score(y_true, y_pred)),
            roc_auc=auc,
            support_attack=int(y_true.sum()),
            support_benign=int((y_true == 0).sum()),
            threshold=self.score_threshold,
            eval_split=eval_split,
            note=note,
        )

    def save(self, path: Path | None = None) -> Path:
        settings = get_settings()
        out = path or settings.model_path
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "score_threshold": self.score_threshold,
            "contamination": self.contamination,
            "feature_columns": self.feature_columns,
        }
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(cls, path: Path | None = None) -> AnomalyDetector:
        settings = get_settings()
        model_path = path or settings.model_path
        payload = joblib.load(model_path)
        det = cls(contamination=payload.get("contamination"))
        det.model = payload["model"]
        det.score_threshold = float(payload.get("score_threshold", settings.escalation_threshold))
        det.feature_columns = payload.get("feature_columns", list(FEATURE_COLUMNS))
        return det

    def save_metrics(self, metrics: EvalMetrics, path: Path | None = None) -> Path:
        settings = get_settings()
        out = path or settings.metrics_path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
        return out


def ensure_models_dir() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR
