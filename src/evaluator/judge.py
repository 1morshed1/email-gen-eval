# src/evaluator/judge.py
import json
import re
import time
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from src.config import settings


def get_judge_model():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=settings.groq_api_key,
        temperature=0.0,
    )


def _get_content(result) -> str:
    content = result.content
    if isinstance(content, list):
        content = "\n".join(str(c) for c in content)
    return content


def _invoke_with_retry(model, messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            return model.invoke(messages)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 10 * (attempt + 1)
                print(f"    Judge rate limited, waiting {wait}s...")
                time.sleep(wait)
                if attempt == max_retries - 1:
                    raise
            else:
                raise


def judge_fact_inclusion(email_body: str, key_facts: list[str]) -> float:
    model = get_judge_model()
    facts_str = "\n".join(f"{i+1}. {f}" for i, f in enumerate(key_facts))

    prompt = f"""You are an evaluation judge. Determine if each fact below is included
(semantically, not necessarily verbatim) in the email.

Email:
\"\"\"
{email_body}
\"\"\"

Facts to check:
{facts_str}

Respond with ONLY a JSON object: {{"results": [true/false for each fact]}}"""

    result = _invoke_with_retry(model, [
        SystemMessage(content="You are a precise evaluation judge. Respond only with valid JSON."),
        HumanMessage(content=prompt),
    ])

    try:
        cleaned = re.sub(r"```json\s*|\s*```", "", _get_content(result).strip())
        data = json.loads(cleaned)
        results = data["results"]
        return sum(1 for r in results if r) / len(key_facts)
    except (json.JSONDecodeError, KeyError):
        return 0.0


def judge_tone_alignment(email_body: str, requested_tone: str) -> float:
    model = get_judge_model()

    prompt = f"""Rate how well this email matches the requested tone "{requested_tone}"
on a scale of 1-5.

Email:
\"\"\"
{email_body}
\"\"\"

Consider: word choice, formality level, urgency signals, emotional register.

Respond with ONLY a JSON object: {{"score": <1-5>, "reasoning": "<brief explanation>"}}"""

    result = _invoke_with_retry(model, [
        SystemMessage(content="You are a precise evaluation judge. Respond only with valid JSON."),
        HumanMessage(content=prompt),
    ])

    try:
        cleaned = re.sub(r"```json\s*|\s*```", "", _get_content(result).strip())
        data = json.loads(cleaned)
        return (data["score"] - 1) / 4  # normalize 1-5 to 0-1
    except (json.JSONDecodeError, KeyError):
        return 0.0


def judge_clarity_conciseness(email_body: str) -> float:
    model = get_judge_model()

    prompt = f"""Rate the clarity and conciseness of this email on a scale of 1-5.

Email:
\"\"\"
{email_body}
\"\"\"

Consider: Is the purpose immediately clear? Are sentences direct? Is there unnecessary filler?

Respond with ONLY a JSON object: {{"score": <1-5>, "reasoning": "<brief explanation>"}}"""

    result = _invoke_with_retry(model, [
        SystemMessage(content="You are a precise evaluation judge. Respond only with valid JSON."),
        HumanMessage(content=prompt),
    ])

    try:
        cleaned = re.sub(r"```json\s*|\s*```", "", _get_content(result).strip())
        data = json.loads(cleaned)
        return (data["score"] - 1) / 4
    except (json.JSONDecodeError, KeyError):
        return 0.0
