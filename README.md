# MathModelOps-Lab

MathModelOps Lab is a beginner-friendly Python project for learning CI/CD with FastAPI and machine learning.
The model learns a calculus function approximation for:

f(x) = sin(x)

using polynomial regression on synthetic noisy data.

## What is implemented now

- FastAPI app with `GET /health` and `POST /predict`
- Deterministic training script that saves a versioned model artifact
- Tests for API behavior and model training quality
- CI workflow for lint, format checks, tests, and Docker build
- Deployment workflow template with hints

## Quick start

1. Create and activate a virtual environment.
1. Install dependencies:

```bash
make install
```

1. Train your first model artifact:

```bash
make train
```

1. Run the API:

```bash
make run
```

1. Try endpoints:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"x": 1.2}'
```

## Development commands

```bash
make lint
make test
```

## Project structure

```text
app/
  main.py               # FastAPI routes and dependency wiring
  model_service.py      # Model artifact loading and prediction wrapper
  schemas.py            # Request/response models
training/
  train.py              # Dataset generation, training, RMSE evaluation, artifact save
tests/
  test_api.py
  test_training.py
.github/workflows/
  ci.yml
  deploy-staging-template.yml
```

## CI/CD learning hints

- Keep model changes small so CI failures are easy to reason about.
- Protect `main` with required checks from the CI workflow.
- Add deploy steps gradually in the staging template workflow.
- Add a smoke test after deployment by calling `/health`.
- Keep secrets in GitHub Actions secrets, never in code.

## Next steps you can implement

- Add a real staging provider in `.github/workflows/deploy-staging-template.yml`
- Add model quality gate in CI that fails if RMSE > 0.20
- Add model version bump rules tied to Git tags
