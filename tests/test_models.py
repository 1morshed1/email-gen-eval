import pytest
from src.generator.models import EmailRequest, EmailResponse, Tone


def test_email_request_valid():
    req = EmailRequest(
        intent="Follow up after meeting",
        key_facts=["Met on Monday", "Discussed Q3 budget"],
        tone=Tone.FORMAL,
    )
    assert req.intent == "Follow up after meeting"
    assert len(req.key_facts) == 2
    assert req.tone == Tone.FORMAL


def test_email_request_rejects_empty_intent():
    with pytest.raises(ValueError):
        EmailRequest(intent="", key_facts=["fact"], tone=Tone.FORMAL)


def test_email_request_rejects_empty_facts():
    with pytest.raises(ValueError):
        EmailRequest(intent="Follow up", key_facts=[], tone=Tone.FORMAL)


def test_email_response_fields():
    resp = EmailResponse(
        subject_line="Follow Up: Q3 Budget Discussion",
        body="Dear Team,\n\nThank you for the meeting.",
        model_used="gemini",
        generation_time=1.23,
    )
    assert resp.subject_line == "Follow Up: Q3 Budget Discussion"
    assert resp.generation_time == 1.23


def test_tone_enum_values():
    assert Tone.FORMAL.value == "formal"
    assert Tone.CASUAL.value == "casual"
    assert Tone.URGENT.value == "urgent"
    assert Tone.EMPATHETIC.value == "empathetic"
