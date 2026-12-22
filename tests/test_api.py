
from fastapi.testclient import TestClient

from app.main import app
from unittest.mock import MagicMock

import app.api.routes as routes
from app.services.deepseek_service import DeepSeekServiceError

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



def test_ask_endpoint_success(monkeypatch):

    monkeypatch.setattr(
        routes,
        "deepseek_service",
        MagicMock()
    )

    monkeypatch.setattr(
        routes,
        "answer_question",
        lambda **kwargs: {
            "answer": "Employees receive 12 days of casual leave.",
            "sources": [
                {
                    "source_filename": "HR_Policy.pdf",
                    "page_number": 1,
                }
            ],
        },
    )

    response = client.post(
        "/api/ask",
        json={
            "question": "How many casual leave days are available?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "12 days" in data["answer"]
    assert data["sources"][0]["source_filename"] == "HR_Policy.pdf"


def test_ask_endpoint_rejects_invalid_request():

    response = client.post(
        "/api/ask",
        json={
            "question": "",
            "top_k": 3,
        },
    )

    assert response.status_code == 422


def test_ask_endpoint_handles_deepseek_error(monkeypatch):

    monkeypatch.setattr(
        routes,
        "deepseek_service",
        MagicMock()
    )

    def raise_deepseek_error(**kwargs):
        raise DeepSeekServiceError(
            "Failed to generate an answer using DeepSeek."
        )

    monkeypatch.setattr(
        routes,
        "answer_question",
        raise_deepseek_error
    )

    response = client.post(
        "/api/ask",
        json={
            "question": "What is the leave policy?",
        },
    )

    assert response.status_code == 502


def test_ask_endpoint_handles_unexpected_error(monkeypatch):

    monkeypatch.setattr(
        routes,
        "deepseek_service",
        MagicMock()
    )

    def raise_unexpected_error(**kwargs):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr(
        routes,
        "answer_question",
        raise_unexpected_error
    )

    response = client.post(
        "/api/ask",
        json={
            "question": "What is the leave policy?",
        },
    )

    assert response.status_code == 500
