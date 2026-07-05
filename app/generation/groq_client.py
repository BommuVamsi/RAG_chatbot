# Single Groq client. Hard timeout enforced on every call.
# Returns None if Groq fails — caller handles Outcome 3.

import logging
from groq import AsyncGroq
from app.config import settings

logger = logging.getLogger(__name__)
_client: AsyncGroq | None = None


def get_client() -> AsyncGroq:
    global _client
    if _client is None:
        _client = AsyncGroq(api_key=settings.GROQ_API_KEY)
    return _client


async def generate(messages: list[dict]) -> str | None:
    """
    Call Groq to generate a response.
    Returns the response text on success.
    Returns None if the call fails for any reason.
    WHY return None instead of raising:
        The caller (pipeline) decides the behaviour.
        Returning None → Outcome 3 (unavailable).
    """
    try:
        client = get_client()
        response = await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            max_tokens=settings.GROQ_MAX_TOKENS,
            temperature=settings.GROQ_TEMPERATURE,
            timeout=settings.GROQ_TIMEOUT_SECONDS,
        )
        return response.choices[0].message.content

    except Exception as e:
        logger.error("generation.groq_failed", extra={"error": str(e)})
        return None
