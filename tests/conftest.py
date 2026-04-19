from app.main import get_predictor


def pytest_runtest_setup() -> None:
    get_predictor.cache_clear()
