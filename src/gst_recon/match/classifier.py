"""Pair classifier: P(book invoice and GSTR-2B row are the same invoice).

Default is logistic regression (works with few labels, coefficients are
explainable); LightGBM is optional (`pip install lightgbm`, `match.ml.model:
lightgbm`). Saved with joblib together with the feature names it was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from gst_recon.match.features import FEATURE_NAMES

MODEL_VERSION = 1


@dataclass
class PairClassifier:
    kind: str
    model: Any
    feature_names: tuple[str, ...] = FEATURE_NAMES
    n_train: int = 0
    n_positive: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return np.zeros(0)
        return self.model.predict_proba(x)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "version": MODEL_VERSION,
                "kind": self.kind,
                "model": self.model,
                "feature_names": self.feature_names,
                "n_train": self.n_train,
                "n_positive": self.n_positive,
                "meta": self.meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> PairClassifier:
        data = joblib.load(path)  # local file written by `save`; never loaded from the network
        if data.get("version") != MODEL_VERSION or tuple(data["feature_names"]) != FEATURE_NAMES:
            raise ValueError(f"{path} was trained with different features; retrain it")
        return cls(
            data["kind"],
            data["model"],
            tuple(data["feature_names"]),
            data["n_train"],
            data["n_positive"],
            data.get("meta", {}),
        )


def train_classifier(
    x: np.ndarray, y: np.ndarray, kind: str = "logistic", seed: int = 0
) -> PairClassifier:
    if len(set(y.tolist())) < 2:
        raise ValueError("training data needs both matching and non-matching pairs")
    model: Pipeline | Any
    if kind == "logistic":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, random_state=seed),
        )
    elif kind == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("LightGBM is not installed: pip install lightgbm") from exc
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
    else:
        raise ValueError(f"unknown classifier kind {kind!r}")
    model.fit(x, y)
    return PairClassifier(kind, model, FEATURE_NAMES, len(y), int(y.sum()))
