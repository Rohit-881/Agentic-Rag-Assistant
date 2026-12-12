
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_homepage():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == (
        "Welcome to Intelligent Enterprise Knowledge Assistant"
    )


def test_health_endpoint():

    response = client.get("/api/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["application"] == (
        "Intelligent Enterprise Knowledge Assistant"
    )


def test_swagger_documentation():

    response = client.get("/docs")

    assert response.status_code == 200
