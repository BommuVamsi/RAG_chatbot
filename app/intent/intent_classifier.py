# Intent classifier — determines what the user wants BEFORE hitting the RAG pipeline.
#
# HOW IT WORKS:
#   1. Sends user message to Groq with a classification system prompt
#   2. Groq returns one word: GREETING, INTRO, or QUESTION
#   3. The chat router uses this to decide which handler to run
#
# WHY THIS APPROACH (vs. hardcoded keywords):
#   - Handles infinite language variations, typos, slang, multilingual input
#   - Adding new intents = changing the prompt, not the code
#   - This is the standard pattern at Google, Meta, Stripe, etc.
#
# FAIL-SAFE DESIGN:
#   If the LLM call fails → return QUESTION (go to RAG pipeline).
#   This is "fail open to RAG" — the opposite of the safety filter
#   which "fails closed to BLOCKED".
#   WHY: A greeting misclassified as a question still gets a reasonable
#   answer from the RAG pipeline. But a question misclassified as greeting
#   would get a useless "Namaste!" response.

import logging
from enum import Enum
from groq import AsyncGroq
from app.config import settings
from app.intent.intent_prompts import (
    INTENT_CLASSIFICATION_PROMPT,
    GREETING_SYSTEM_PROMPT,
    INTRO_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


# ── Intent Enum ────────────────────────────────────────────────────────────
# str mixin so it serializes cleanly in JSON responses and logs.

class UserIntent(str, Enum):
    GREETING = "greeting"   # hi, hello, namaste, etc.
    INTRO    = "intro"      # who are you, what can you do
    QUESTION = "question"   # anything else → RAG pipeline


# ── Groq Client (lazy singleton) ──────────────────────────────────────────
# Same pattern as app/safety/filter.py and app/generation/groq_client.py.
# One client instance, reused across all requests.

_client: AsyncGroq | None = None

def _get_client() -> AsyncGroq:
    global _client
    if _client is None:
        _client = AsyncGroq(api_key=settings.GROQ_API_KEY)
    return _client


# ── Mapping from LLM output → enum ────────────────────────────────────────
# The LLM returns a raw string like "GREETING". This dict converts it to
# the enum. Anything unrecognized → defaults to QUESTION (safe fallback).

_INTENT_MAP = {
    "GREETING": UserIntent.GREETING,
    "INTRO":    UserIntent.INTRO,
    "QUESTION": UserIntent.QUESTION,
}


# ── Classify intent ───────────────────────────────────────────────────────

async def classify_intent(message: str) -> UserIntent:
    """
    Classify a user message into GREETING, INTRO, or QUESTION.

    Uses Groq LLM with:
    - temperature=0  → deterministic (same input = same output)
    - max_tokens=10  → fast (we only need one word back)
    - timeout=5      → fail fast (this is a pre-processing step)

    Returns UserIntent.QUESTION on any failure (safe fallback to RAG).
    """
    try:
        client = _get_client()
        response = await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": INTENT_CLASSIFICATION_PROMPT},
                {"role": "user",   "content": message},
            ],
            max_tokens=10,       # one word is all we need
            temperature=0,       # deterministic classification
            timeout=5,           # fail fast — don't block the pipeline
        )
        raw = response.choices[0].message.content.strip().upper()

        # Map to enum, default to QUESTION if unrecognized
        intent = _INTENT_MAP.get(raw, UserIntent.QUESTION)

        logger.info("intent.classified", extra={
            "intent": intent.value,
            "raw_response": raw,
            "message_preview": message[:50],
        })
        return intent

    except Exception as e:
        # If classification fails → fall back to QUESTION (RAG pipeline).
        # WHY not fail to GREETING: A question going to RAG is fine.
        # A question getting a "Namaste!" response is terrible UX.
        logger.warning("intent.classification_failed", extra={
            "error": str(e),
            "message_preview": message[:50],
        })
        return UserIntent.QUESTION


# ── Generate intent-specific response ─────────────────────────────────────

async def generate_intent_response(
    intent: UserIntent,
    message: str,
) -> str | None:
    """
    Generate a greeting or intro response using Groq.

    Uses the intent-specific system prompt so the LLM produces
    a warm, varied, on-brand response (not the same static string).

    Returns None if generation fails (caller handles Outcome 3).
    """
    # Pick the right system prompt based on intent
    system_prompt = {
        UserIntent.GREETING: GREETING_SYSTEM_PROMPT,
        UserIntent.INTRO:    INTRO_SYSTEM_PROMPT,
    }.get(intent)

    if system_prompt is None:
        # This should never be called for QUESTION intent
        logger.error("intent.invalid_generate_call", extra={"intent": intent.value})
        return None

    try:
        client = _get_client()
        response = await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": message},
            ],
            max_tokens=settings.GROQ_MAX_TOKENS,
            temperature=0.7,     # slightly creative for varied greetings
            timeout=settings.GROQ_TIMEOUT_SECONDS,
        )
        return response.choices[0].message.content

    except Exception as e:
        logger.error("intent.generation_failed", extra={
            "intent": intent.value,
            "error": str(e),
        })
        return None
