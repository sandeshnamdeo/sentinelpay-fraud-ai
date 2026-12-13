import os
from google import genai

def generate_fraud_brief(tx: dict) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Gemini summary unavailable; showing core model signals."

    prompt = (
        "You are a senior payment fraud analyst. In 2 concise sentences, explain "
        "why this transaction received its decision and give one recommended next action.\n"
        f"Transaction data: {tx}"
    )
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-4-hydrogen",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as exc:
        print("GEMINI ERRO  R:", repr(exc))
        return "Gemini summary temporarily unavailable; review the model risk signals above."