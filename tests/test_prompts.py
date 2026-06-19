# tests/test_prompts.py
from src.generator.prompts import build_prompt_messages
from src.generator.models import Tone


def test_build_prompt_messages_returns_list():
    messages = build_prompt_messages(
        intent="Request project update",
        key_facts=["Deadline is Friday", "Need status from engineering"],
        tone=Tone.FORMAL,
    )
    assert isinstance(messages, list)
    assert len(messages) >= 3


def test_system_message_has_role():
    messages = build_prompt_messages(
        intent="Thank client",
        key_facts=["Project delivered on time"],
        tone=Tone.CASUAL,
    )
    system_msg = messages[0]
    assert system_msg[0] == "system"
    assert "communication specialist" in system_msg[1].lower()


def test_user_message_contains_input():
    messages = build_prompt_messages(
        intent="Schedule meeting",
        key_facts=["Tuesday 2pm", "Conference room B"],
        tone=Tone.FORMAL,
    )
    user_msg = messages[-1]
    assert user_msg[0] == "human"
    assert "Schedule meeting" in user_msg[1]
    assert "Tuesday 2pm" in user_msg[1]
    assert "formal" in user_msg[1].lower()


def test_few_shot_examples_present():
    messages = build_prompt_messages(
        intent="Follow up",
        key_facts=["Met yesterday"],
        tone=Tone.URGENT,
    )
    assert len(messages) >= 8
