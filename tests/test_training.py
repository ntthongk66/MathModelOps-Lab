from pathlib import Path

import joblib

from training.train import train_and_save


def test_train_and_save_creates_artifact_with_expected_metadata(tmp_path: Path) -> None:
    output_path = tmp_path / "polynomial_model.joblib"

    metadata = train_and_save(output_path=output_path)

    assert output_path.exists()
    assert metadata["target_function"] == "sin(x)"
    assert metadata["rmse"] <= 0.20

    payload = joblib.load(output_path)
    assert "pipeline" in payload
    assert "metadata" in payload
