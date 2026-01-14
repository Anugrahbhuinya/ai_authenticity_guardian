from openai import AzureOpenAI
import os

# ---------------------------------------
# Azure OpenAI client
# ---------------------------------------
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    api_version="2024-02-01",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# ---------------------------------------
# Explanation generator
# ---------------------------------------
def generate_explanation(context: dict):
    """
    context = {
        "type": "image" | "video",
        "ai_probability": float,
        "confidence": str,
        "metadata": dict,
        "azure_vision": dict,
        "temporal_variance": optional
    }
    """

    prompt = f"""
You are an AI forensic assistant.

Explain the authenticity analysis in simple, neutral language.

Context:
- Content type: {context.get("type")}
- AI probability: {context.get("ai_probability")}
- Confidence level: {context.get("confidence")}
- Metadata findings: {context.get("metadata")}
- Azure Vision summary: {context.get("azure_vision")}
- Temporal variance (if video): {context.get("temporal_variance")}

Rules:
- Do NOT claim absolute certainty
- Do NOT accuse or alarm
- Be concise (3–5 sentences)
- Focus on evidence-based reasoning
"""

    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You explain AI decisions responsibly."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=180
    )

    return response.choices[0].message.content.strip()
