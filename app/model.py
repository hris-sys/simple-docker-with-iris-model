"""Model loader and prediction wrapper."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

import joblib
import numpy as np

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "iris_model.joblib"


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is attempted but no model is loaded."""


class PredictionError(RuntimeError):
    """Raised when the underlying model fails to produce a prediction."""


class IrisModel:
    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
        self._model = None
        self._feature_names: List[str] = []
        self._target_names: List[str] = []

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                "Run `python train_model.py` before starting the API."
            )
        bundle = joblib.load(self.model_path)
        self._model = bundle["model"]
        self._feature_names = bundle["feature_names"]
        self._target_names = bundle["target_names"]

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def feature_names(self) -> List[str]:
        return list(self._feature_names)

    @property
    def target_names(self) -> List[str]:
        return list(self._target_names)

    @property
    def model_type(self) -> str:
        return type(self._model).__name__ if self._model is not None else "None"

    def predict(self, features: List[List[float]]) -> List[dict]:
        estimator = self._model
        if estimator is None:
            raise ModelNotLoadedError("Model is not loaded.")

        try:
            X = np.asarray(features, dtype=float)
            if X.ndim != 2 or X.shape[1] != len(self._feature_names):
                raise PredictionError(
                    f"Expected input of shape (n_samples, {len(self._feature_names)}), "
                    f"got {X.shape}."
                )
            preds = estimator.predict(X)
            probs = estimator.predict_proba(X)
        except PredictionError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise PredictionError(f"Model failed during prediction: {exc}") from exc

        results = []
        for idx, prob_row in zip(preds, probs):
            results.append(
                {
                    "predicted_class": self._target_names[int(idx)],
                    "predicted_class_index": int(idx),
                    "probabilities": {
                        name: float(p) for name, p in zip(self._target_names, prob_row)
                    },
                }
            )
        return results
