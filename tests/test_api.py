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
        model_used="gemini",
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
        assert data["model_used"] == "gemini"


def test_generate_with_model_param():
    mock_response = EmailResponse(
        subject_line="Groq Subject",
        body="Hey,\n\nTest.\n\nCheers",
        model_used="groq",
        generation_time=0.8,
    )

    with patch("src.api.routes.generate_email", return_value=mock_response):
        response = client.post(
            "/generate?model=groq",
            json={
                "intent": "Test",
                "key_facts": ["Fact"],
                "tone": "casual",
            },
        )
        assert response.status_code == 200
        assert response.json()["model_used"] == "groq"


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
