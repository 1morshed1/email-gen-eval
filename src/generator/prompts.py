from src.generator.models import Tone

SYSTEM_PROMPT = """You are a senior business communication specialist with 15 years of experience \
crafting professional emails for Fortune 500 executives. You write clear, impactful emails that \
achieve their intended purpose while maintaining the appropriate tone.

Rules:
- Always include a subject line prefixed with "Subject: "
- Include a professional greeting and closing
- Seamlessly incorporate ALL provided key facts into the email body
- Match the requested tone precisely
- Keep emails concise: 50-300 words for the body
- Use proper paragraph structure (2-5 paragraphs)"""

FEW_SHOT_EXAMPLES = [
    {
        "intent": "Follow up after a client meeting",
        "key_facts": ["Met on March 15th", "Discussed partnership terms", "Next step is a signed LOI"],
        "tone": "formal",
        "email": """Subject: Follow-Up: Partnership Discussion — March 15th

Dear [Client Name],

Thank you for taking the time to meet on March 15th. It was a productive discussion, and I appreciate your openness in exploring this partnership.

As we discussed, the partnership terms align well with both our organizations' goals. To move forward, the next step would be to prepare and execute a signed Letter of Intent (LOI) outlining the key terms we agreed upon.

I will have our legal team draft the LOI and share it with you by end of this week. Please let me know if you have any questions or additional points to include.

Best regards,
[Your Name]""",
    },
    {
        "intent": "Request a project status update from a team member",
        "key_facts": ["Project Alpha deadline is April 30", "Client asked for a progress report", "Need update by end of day"],
        "tone": "urgent",
        "email": """Subject: URGENT: Project Alpha Status Update Needed by EOD

Hi [Team Member],

I need a status update on Project Alpha as soon as possible — the client has requested a progress report, and our deadline is April 30.

Please send me the following by end of day today:
- Current completion percentage
- Any blockers or risks
- Revised timeline if applicable

This is time-sensitive. Let me know immediately if you need help unblocking anything.

Thanks,
[Your Name]""",
    },
    {
        "intent": "Thank a colleague for helping with a presentation",
        "key_facts": ["Helped with the Q2 sales deck", "Presentation was well-received by leadership", "Offered to help again next quarter"],
        "tone": "casual",
        "email": """Subject: Thanks for the Help on the Q2 Deck!

Hey [Colleague],

Just wanted to say a huge thank you for helping out with the Q2 sales deck. Your input really made a difference — leadership loved the presentation!

I really appreciate you offering to help again next quarter too. I'll definitely take you up on that when the time comes.

Thanks again — you're a rockstar!

Cheers,
[Your Name]""",
    },
]


def build_prompt_messages(
    intent: str, key_facts: list[str], tone: Tone
) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []

    messages.append(("system", SYSTEM_PROMPT))

    for ex in FEW_SHOT_EXAMPLES:
        facts_str = "\n".join(f"- {f}" for f in ex["key_facts"])
        human_text = f"Intent: {ex['intent']}\n\nKey Facts:\n{facts_str}\n\nTone: {ex['tone']}"
        messages.append(("human", human_text))
        messages.append(("ai", ex["email"]))

    facts_str = "\n".join(f"- {f}" for f in key_facts)
    user_text = f"Intent: {intent}\n\nKey Facts:\n{facts_str}\n\nTone: {tone.value}"
    messages.append(("human", user_text))

    return messages
