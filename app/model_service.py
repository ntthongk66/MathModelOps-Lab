from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np


class ModelNotReadyError(RuntimeError):
    """Raised when model artifact exists but content is invalid."""


@dataclass
class Predictor:
    model: Any
    version: str

    @classmethod
    def from_artifact(cls, artifact_path: Path) -> "Predictor":
        if not artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {artifact_path}")

        payload = joblib.load(artifact_path)
        if not isinstance(payload, dict) or "pipeline" not in payload or "metadata" not in payload:
            raise ModelNotReadyError("Artifact format is invalid. Expected keys: pipeline, metadata")

        metadata = payload["metadata"]
        version = str(metadata.get("version", "unknown"))
        return cls(model=payload["pipeline"], version=version)

    def predict(self, x: float) -> float:
        output = self.model.predict(np.array([[x]], dtype=float))
        return float(output[0])
