# src/evaluator/metrics.py
import re
from src.evaluator.judge import judge_fact_inclusion, judge_tone_alignment, judge_clarity_conciseness

GREETINGS = ["dear", "hi", "hey", "hello", "good morning", "good afternoon"]
CLOSINGS = ["regards", "sincerely", "best", "thanks", "thank you", "cheers", "warm", "yours"]


def fact_inclusion_score(email_body: str, key_facts: list[str]) -> float:
    return judge_fact_inclusion(email_body, key_facts)


def tone_alignment_score(email_body: str, requested_tone: str) -> float:
    return judge_tone_alignment(email_body, requested_tone)


def structure_conciseness_score(email_body: str) -> float:
    lines = email_body.strip().split("\n")
    words = email_body.split()
    word_count = len(words)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", email_body.strip()) if p.strip()]
    para_count = len(paragraphs)

    first_line = lines[0].strip().lower() if lines else ""
    has_greeting = any(first_line.startswith(g) for g in GREETINGS)

    last_lines = " ".join(lines[-3:]).lower() if lines else ""
    has_closing = any(c in last_lines for c in CLOSINGS)

    prog_score = 0.0
    checks = 0

    checks += 1
    prog_score += 1.0 if has_greeting else 0.0

    checks += 1
    prog_score += 1.0 if has_closing else 0.0

    checks += 1
    if 2 <= para_count <= 5:
        prog_score += 1.0
    elif para_count == 1 or para_count == 6:
        prog_score += 0.5
    else:
        prog_score += 0.0

    checks += 1
    if 50 <= word_count <= 300:
        prog_score += 1.0
    elif 30 <= word_count < 50 or 300 < word_count <= 400:
        prog_score += 0.5
    else:
        prog_score += 0.0

    programmatic = prog_score / checks

    llm_score = judge_clarity_conciseness(email_body)

    return round(0.4 * programmatic + 0.6 * llm_score, 4)
