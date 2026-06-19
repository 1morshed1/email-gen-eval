# src/generator/engine.py
import time

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from src.config import settings
from src.generator.models import EmailRequest, EmailResponse, Tone
from src.generator.prompts import build_prompt_messages

MODEL_MAP = {
    "llama-70b": "llama-3.3-70b-versatile",
    "llama-8b": "llama-3.1-8b-instant",
}


def get_model(model_name: str):
    if model_name in MODEL_MAP:
        return ChatGroq(
            model=MODEL_MAP[model_name],
            groq_api_key=settings.groq_api_key,
            temperature=0.7,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from: {list(MODEL_MAP.keys())}")


def _tuples_to_messages(tuples: list[tuple[str, str]]):
    mapping = {"system": SystemMessage, "human": HumanMessage, "ai": AIMessage}
    return [mapping[role](content=text) for role, text in tuples]


def _parse_email_output(raw: str) -> tuple[str, str]:
    lines = raw.strip().split("\n")
    subject = ""
    body_lines = []
    found_subject = False

    for line in lines:
        if not found_subject and line.lower().startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            found_subject = True
        elif found_subject:
            body_lines.append(line)

    body = "\n".join(body_lines).strip()
    if not subject:
        subject = "No Subject"
        body = raw.strip()

    return subject, body


def generate_email(request: EmailRequest, model_name: str = "llama-70b", max_retries: int = 3) -> EmailResponse:
    prompt_tuples = build_prompt_messages(request.intent, request.key_facts, request.tone)
    messages = _tuples_to_messages(prompt_tuples)

    start = time.time()
    for attempt in range(max_retries):
        try:
            model = get_model(model_name)
            result = model.invoke(messages)
            break
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 10 * (attempt + 1)
                print(f"    Rate limited, waiting {wait}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait)
                if attempt == max_retries - 1:
                    raise
            else:
                raise
    elapsed = time.time() - start

    content = result.content
    if isinstance(content, list):
        content = "\n".join(str(c) for c in content)
    subject, body = _parse_email_output(content)

    return EmailResponse(
        subject_line=subject,
        body=body,
        model_used=model_name,
        generation_time=round(elapsed, 3),
    )
