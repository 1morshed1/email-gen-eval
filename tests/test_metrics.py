# tests/test_metrics.py
from unittest.mock import patch
from src.evaluator.metrics import (
    fact_inclusion_score,
    tone_alignment_score,
    structure_conciseness_score,
)


def test_fact_inclusion_score():
    with patch("src.evaluator.metrics.judge_fact_inclusion", return_value=0.8):
        score = fact_inclusion_score(
            email_body="Some email text",
            key_facts=["fact1", "fact2"],
        )
        assert score == 0.8


def test_tone_alignment_score():
    with patch("src.evaluator.metrics.judge_tone_alignment", return_value=0.75):
        score = tone_alignment_score(
            email_body="Some email text",
            requested_tone="formal",
        )
        assert score == 0.75


def test_structure_conciseness_programmatic_checks():
    good_email = "Dear Team,\n\nFirst paragraph here.\n\nSecond paragraph here.\n\nBest regards,\nName"
    with patch("src.evaluator.metrics.judge_clarity_conciseness", return_value=0.75):
        score = structure_conciseness_score(good_email)
        assert 0.0 <= score <= 1.0


def test_structure_conciseness_no_greeting():
    bad_email = "Here is some content without a greeting.\n\nAnother paragraph."
    with patch("src.evaluator.metrics.judge_clarity_conciseness", return_value=0.5):
        score = structure_conciseness_score(bad_email)
        assert 0.0 <= score <= 1.0


def test_structure_conciseness_too_long():
    long_email = "Dear Team,\n\n" + ("word " * 400) + "\n\nBest regards,\nName"
    with patch("src.evaluator.metrics.judge_clarity_conciseness", return_value=0.5):
        score = structure_conciseness_score(long_email)
        assert score < 0.9
