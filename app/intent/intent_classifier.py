# Query understanding — extracts BOTH intent AND structured metadata in one LLM call.
#
# HOW IT WORKS:
#   1. Sends user message to Groq with the query understanding prompt
#   2. Groq returns structured JSON: {intent, category, diet_type, product_name, query_type, top_k}
#   3. The chat router uses this to:
#      a. Route greetings/intros to direct response generation
#      b. Build smart Pinecone filters for QUESTION intent
#      c. Set dynamic top_k based on query breadth
#
# WHY THIS REPLACES classify_intent():
#   The old classifier only told us GREETING/INTRO/QUESTION.
#   For QUESTION, we threw away all understanding and did blind vector search.
#   Now one LLM call gives us rich metadata to search precisely.
#
# FAIL-SAFE DESIGN:
#   If the LLM call fails or returns invalid JSON → return a default QueryContext
#   with intent=QUESTION, no filters, top_k=3. This falls back to the old
#   behavior (blind search) — safe but less precise.

import json
import logging
from dataclasses import dataclass
from enum import Enum

from groq import AsyncGroq

from app.config import settings
from app.intent.intent_prompts import (
    QUERY_UNDERSTANDING_PROMPT,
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


# ── QueryContext ───────────────────────────────────────────────────────────
# This is the structured output from query understanding.
# The chat router and retrieval layer both read from this.

@dataclass
class QueryContext:
    """
    Structured output from the query understanding LLM call.

    Fields:
        intent:       GREETING, INTRO, or QUESTION
        category:     "pickle", "sweet", "snack", or None (all/unspecified)
        diet_type:    "veg", "non_veg", or None (both/unspecified)
        product_name: Specific product name, or None
        query_type:   "catalog", "price", "ingredients", "delivery", etc. or None
        top_k:        Number of docs to retrieve (2-6), determined by query breadth
    """
    intent:       UserIntent
    category:     str | None = None
    diet_type:    str | None = None
    product_name: str | None = None
    query_type:   str | None = None
    top_k:        int = 3  # default, overridden by LLM


# Default context returned when query understanding fails.
# Falls back to old behavior: blind search with top_k=3.
_DEFAULT_CONTEXT = QueryContext(intent=UserIntent.QUESTION, top_k=3)


# ── Groq Client (lazy singleton) ──────────────────────────────────────────
# Same pattern as app/safety/filter.py and app/generation/groq_client.py.

_client: AsyncGroq | None = None

def _get_client() -> AsyncGroq:
    global _client
    if _client is None:
        _client = AsyncGroq(api_key=settings.GROQ_API_KEY)
    return _client


# ── Intent mapping ────────────────────────────────────────────────────────

_INTENT_MAP = {
    "GREETING": UserIntent.GREETING,
    "INTRO":    UserIntent.INTRO,
    "QUESTION": UserIntent.QUESTION,
}


# ── Query Understanding ──────────────────────────────────────────────────

async def understand_query(message: str) -> QueryContext:
    """
    Analyze a user message and extract intent + structured metadata.

    Returns a QueryContext with:
    - intent: what kind of message (GREETING, INTRO, QUESTION)
    - category, diet_type, product_name: metadata filters for Pinecone
    - query_type: what aspect the user is asking about
    - top_k: how many docs to retrieve (LLM decides based on query breadth)

    Uses Groq LLM with:
    - temperature=0        → deterministic (same input = same output)
    - max_tokens=150       → enough for JSON response
    - response_format=json → guarantees valid JSON output
    - timeout=5            → fail fast (pre-processing step)

    Returns _DEFAULT_CONTEXT on any failure (safe fallback to blind search).
    """
    try:
        client = _get_client()
        response = await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": QUERY_UNDERSTANDING_PROMPT},
                {"role": "user",   "content": message},
            ],
            max_tokens=150,
            temperature=0,
            timeout=5,
            response_format={"type": "json_object"},  # guarantees valid JSON
        )

        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)

        # Build QueryContext from parsed JSON
        intent_str = parsed.get("intent", "QUESTION").upper()
        intent = _INTENT_MAP.get(intent_str, UserIntent.QUESTION)

        # Clamp top_k to valid range [2, 6]
        raw_top_k = parsed.get("top_k", 3)
        top_k = max(2, min(6, int(raw_top_k)))

        ctx = QueryContext(
            intent=intent,
            category=parsed.get("category"),
            diet_type=parsed.get("diet_type"),
            product_name=parsed.get("product_name"),
            query_type=parsed.get("query_type"),
            top_k=top_k,
        )

        logger.info("query.understood", extra={
            "intent": ctx.intent.value,
            "category": ctx.category,
            "diet_type": ctx.diet_type,
            "product_name": ctx.product_name,
            "query_type": ctx.query_type,
            "top_k": ctx.top_k,
            "message_preview": message[:50],
        })
        return ctx

    except json.JSONDecodeError as e:
        logger.warning("query.json_parse_failed", extra={
            "error": str(e),
            "message_preview": message[:50],
        })
        return _DEFAULT_CONTEXT

    except Exception as e:
        # If query understanding fails → fall back to blind search.
        # WHY not fail to GREETING: A question going to blind RAG is fine.
        # A question getting a "Namaste!" response is terrible UX.
        logger.warning("query.understanding_failed", extra={
            "error": str(e),
            "message_preview": message[:50],
        })
        return _DEFAULT_CONTEXT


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
    system_prompt = {
        UserIntent.GREETING: GREETING_SYSTEM_PROMPT,
        UserIntent.INTRO:    INTRO_SYSTEM_PROMPT,
    }.get(intent)

    if system_prompt is None:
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
            temperature=0.7,
            timeout=settings.GROQ_TIMEOUT_SECONDS,
        )
        return response.choices[0].message.content

    except Exception as e:
        logger.error("intent.generation_failed", extra={
            "intent": intent.value,
            "error": str(e),
        })
        return None
