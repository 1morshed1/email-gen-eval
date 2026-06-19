# tests/test_api.py
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from src.api.main import app
from src.generator.models import EmailResponse


client = TestClient(app)


def test_root_returns_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_generate_endpoint():
    mock_response = EmailResponse(
        subject_line="Test Subject",
        body="Dear Team,\n\nTest body.\n\nBest,\nName",
        model_used="llama-70b",
        generation_time=1.5,
    )

    with patch("src.api.routes.generate_email", return_value=mock_response):
        response = client.post(
            "/generate",
            json={
                "intent": "Test intent",
                "key_facts": ["Fact one"],
                "tone": "formal",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["subject_line"] == "Test Subject"
        assert data["model_used"] == "llama-70b"


def test_generate_with_model_param():
    mock_response = EmailResponse(
        subject_line="Llama Subject",
        body="Hey,\n\nTest.\n\nCheers",
        model_used="llama-8b",
        generation_time=0.8,
    )

    with patch("src.api.routes.generate_email", return_value=mock_response):
        response = client.post(
            "/generate?model=llama-8b",
            json={
                "intent": "Test",
                "key_facts": ["Fact"],
                "tone": "casual",
            },
        )
        assert response.status_code == 200
        assert response.json()["model_used"] == "llama-8b"


def test_generate_invalid_tone():
    response = client.post(
        "/generate",
        json={
            "intent": "Test",
            "key_facts": ["Fact"],
            "tone": "angry",
        },
    )
    assert response.status_code == 422
