"""Answer generation with the Groq API."""

import os

SYSTEM_PROMPT = """You are HealthSense, a health information assistant.
Answer only from the reference notes given to you. If the notes do not
cover the question, say so plainly.
Give general information only. Do not diagnose the user and do not
prescribe medicine or dosage. Suggest seeing a doctor when symptoms
sound serious, and mention emergency care for warning signs like chest
pain, trouble breathing, fainting or heavy bleeding.
Keep the answer short and easy to read."""


def build_prompt(question, documents):
    notes = []
    for i, doc in enumerate(documents, start=1):
        notes.append(f"Note {i} ({doc['title']}): {doc['content']}")
    joined = "\n\n".join(notes)
    return f"Reference notes:\n{joined}\n\nUser question: {question}"


def generate_answer(question, documents):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return {"answer": fallback_answer(documents),
                "model": "none, GROQ_API_KEY is not set"}

    from groq import Groq

    client = Groq(api_key=api_key)
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, documents)},
        ],
        temperature=0.3,
        max_tokens=500,
    )
    answer = response.choices[0].message.content.strip()
    return {"answer": answer, "model": model}


def fallback_answer(documents):
    """Used when no Groq key is set, so the app still answers locally."""
    if not documents:
        return "I could not find anything in my notes for that. Please try asking in a different way."
    top = documents[0]
    return (
        f"From my notes on {top['title'].lower()}: {top['content']} "
        "This is general information only, not medical advice."
    )
