import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.store import DocumentStore


@pytest.fixture()
def client() -> TestClient:
    """Fresh app with seed documents for each test."""
    return TestClient(create_app(store=DocumentStore(data_file=""), seed=True))


@pytest.fixture()
def empty_client() -> TestClient:
    """Fresh app with no documents."""
    return TestClient(create_app(store=DocumentStore(data_file=""), seed=False))
