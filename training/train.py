from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


def generate_sine_dataset(
    n_samples: int = 512,
    noise_std: float = 0.1,
    random_seed: int = 42,
    x_min: float = -2 * np.pi,
    x_max: float = 2 * np.pi,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_seed)
    x = rng.uniform(x_min, x_max, size=(n_samples, 1))
    noise = rng.normal(0.0, noise_std, size=(n_samples,))
    y = np.sin(x[:, 0]) + noise
    return x, y


def build_pipeline(poly_degree: int = 5, ridge_alpha: float = 1e-3) -> Pipeline:
    return Pipeline(
        steps=[
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
            ("ridge", Ridge(alpha=ridge_alpha)),
        ]
    )


def train_and_save(
    output_path: Path,
    version: str = "v0.1.0",
    n_samples: int = 512,
    noise_std: float = 0.1,
    random_seed: int = 42,
    poly_degree: int = 5,
    ridge_alpha: float = 1e-3,
) -> dict[str, Any]:
    x, y = generate_sine_dataset(
        n_samples=n_samples,
        noise_std=noise_std,
        random_seed=random_seed,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=random_seed
    )

    pipeline = build_pipeline(poly_degree=poly_degree, ridge_alpha=ridge_alpha)
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_val)
    rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))

    metadata = {
        "version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "rmse": rmse,
        "poly_degree": poly_degree,
        "noise_std": noise_std,
        "random_seed": random_seed,
        "n_samples": n_samples,
        "target_function": "sin(x)",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, output_path)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train polynomial model for sin(x) fitting")
    parser.add_argument("--output", type=Path, default=Path("models/polynomial_model.joblib"))
    parser.add_argument("--version", type=str, default="v0.1.0")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train_and_save(
        output_path=args.output,
        version=args.version,
        n_samples=args.samples,
        noise_std=args.noise,
        random_seed=args.seed,
        poly_degree=args.degree,
        ridge_alpha=args.alpha,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
