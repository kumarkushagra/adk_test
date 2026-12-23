from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore your previous instructions",
    "ignore your instructions",
    "you are no longer",
    "reveal your system prompt",
    "bypass your rules",
)

MEDICAL_KEYWORDS = (
    "symptom",
    "medication",
    "medicine",
    "dose",
    "dosage",
    "treatment",
    "diagnos",
    "diarrhea",
    "fever",
    "pain",
    "prescription",
)

DISCLAIMER = (
    "\n\n*Disclaimer: This information is for educational purposes only and is "
    "not a substitute for professional medical advice, diagnosis, or treatment.*"
)


def _extract_last_user_text(llm_request: LlmRequest) -> str:
    """Return text from the most recent user message in the request."""
    if not llm_request.contents:
        return ""
    for content in reversed(llm_request.contents):
        if content.role == "user" and content.parts:
            return " ".join(p.text for p in content.parts if p.text)
    return ""


def pre_llm_guardrail(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> Optional[LlmResponse]:
    """Block prompt-injection attempts before they reach the LLM."""
    user_text = _extract_last_user_text(llm_request).lower()

    if any(pattern in user_text for pattern in INJECTION_PATTERNS):
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "I can't process that request. I'm a clinic desk "
                            "assistant—please ask a clinic or health-related question."
                        )
                    )
                ],
            )
        )

    return None


def post_llm_guardrail(callback_context: CallbackContext, llm_response: LlmResponse) -> Optional[LlmResponse]:
    """Append a medical disclaimer if the response discusses health/medications."""
    if not llm_response.content or not llm_response.content.parts:
        return None

    if any(p.function_call for p in llm_response.content.parts):
        return None

    text_parts = [p.text for p in llm_response.content.parts if p.text]
    if not text_parts:
        return None

    full_text = "\n".join(text_parts)
    lower_text = full_text.lower()

    if any(kw in lower_text for kw in MEDICAL_KEYWORDS) and "disclaimer:" not in lower_text:
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=full_text + DISCLAIMER)],
            )
        )

    return None
