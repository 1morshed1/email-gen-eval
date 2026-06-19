# tests/test_engine.py
from unittest.mock import patch, MagicMock
from src.generator.engine import generate_email, get_model
from src.generator.models import EmailRequest, Tone


def test_get_model_llama_70b():
    with patch("src.generator.engine.ChatGroq") as mock_cls:
        mock_cls.return_value = MagicMock()
        model = get_model("llama-70b")
        mock_cls.assert_called_once()
        assert model is not None


def test_get_model_llama_8b():
    with patch("src.generator.engine.ChatGroq") as mock_cls:
        mock_cls.return_value = MagicMock()
        model = get_model("llama-8b")
        mock_cls.assert_called_once()
        assert model is not None


def test_get_model_invalid():
    import pytest
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("invalid_model")


def test_generate_email_returns_response():
    mock_model = MagicMock()
    mock_model.invoke.return_value = MagicMock(
        content="Subject: Test Subject\n\nDear Team,\n\nThis is the body.\n\nBest,\nName"
    )

    with patch("src.generator.engine.get_model", return_value=mock_model):
        request = EmailRequest(
            intent="Test intent",
            key_facts=["Fact one", "Fact two"],
            tone=Tone.FORMAL,
        )
        response = generate_email(request, model_name="llama-70b")
        assert response.subject_line == "Test Subject"
        assert "body" in response.body.lower() or len(response.body) > 0
        assert response.model_used == "llama-70b"
        assert response.generation_time >= 0
