from enum import Enum
from pydantic import BaseModel, field_validator


class Tone(str, Enum):
    FORMAL = "formal"
    CASUAL = "casual"
    URGENT = "urgent"
    EMPATHETIC = "empathetic"


class EmailRequest(BaseModel):
    intent: str
    key_facts: list[str]
    tone: Tone

    @field_validator("intent")
    @classmethod
    def intent_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("intent must not be empty")
        return v.strip()

    @field_validator("key_facts")
    @classmethod
    def facts_not_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("key_facts must contain at least one fact")
        return v


class EmailResponse(BaseModel):
    subject_line: str
    body: str
    model_used: str
    generation_time: float
