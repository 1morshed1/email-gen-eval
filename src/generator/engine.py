# src/generator/engine.py
import time

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from src.config import settings
from src.generator.models import EmailRequest, EmailResponse, Tone
from src.generator.prompts import build_prompt_messages


def get_model(model_name: str):
    if model_name == "gemini":
        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=settings.google_api_key,
            temperature=0.7,
        )
    elif model_name == "groq":
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=settings.groq_api_key,
            temperature=0.7,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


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


def generate_email(request: EmailRequest, model_name: str = "gemini") -> EmailResponse:
    model = get_model(model_name)
    prompt_tuples = build_prompt_messages(request.intent, request.key_facts, request.tone)
    messages = _tuples_to_messages(prompt_tuples)

    start = time.time()
    result = model.invoke(messages)
    elapsed = time.time() - start

    subject, body = _parse_email_output(result.content)

    return EmailResponse(
        subject_line=subject,
        body=body,
        model_used=model_name,
        generation_time=round(elapsed, 3),
    )
