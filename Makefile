.PHONY: install train run lint format test

install:
	pip install -r requirements-dev.txt

train:
	python -m training.train --output models/polynomial_model.joblib --version v0.1.0

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

lint:
	ruff check .
	black --check .

format:
	black .
	ruff check . --fix

test:
	pytest
