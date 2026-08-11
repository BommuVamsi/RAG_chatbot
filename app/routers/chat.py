# This file implements the exact four outcomes defined at the top of this document.


import uuid
import time
import logging
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import settings
from app.database.session import get_db
from app.safety.filter import check_safety, SafetyDecision
from app.retrieval.embedder import embed_query
from app.retrieval.pinecone_store import retrieve, build_pinecone_filter
from app.generation.groq_client import generate
from app.generation.prompts import build_system_prompt, format_retrieved_docs
from app.verification.price_checker import verify_prices
from app.memory.session_store import get_history, add_messages
from app.intent.intent_classifier import understand_query, generate_intent_response, UserIntent
from app.evaluation.logger import log_interaction

router  = APIRouter()
limiter = Limiter(key_func=get_remote_address)
logger  = logging.getLogger(__name__)

UNAVAILABLE_RESPONSE = (
    f"Our chat assistant is temporarily unavailable. "
    f"Please WhatsApp us at {settings.WHATSAPP_NUMBER}"
)

ABSTAIN_RESPONSE = (
    f"I don't have specific information about that. "
    f"Please ask us on WhatsApp at {settings.WHATSAPP_NUMBER} for accurate details."
)


class ChatRequest(BaseModel):
    message:    str
    session_id: str | None = None


@router.post("/chat/message")
@limiter.limit("20/minute")
async def chat(
    request:    Request,
    body:       ChatRequest,
    db:         AsyncSession = Depends(get_db),
):
    start      = time.time()
    session_id = body.session_id or str(uuid.uuid4())
    message    = body.message.strip()

    # ── SAFETY CHECK ───────────────────────────────────────────────────────
    safety = await check_safety(message)

    if safety.decision == SafetyDecision.BLOCKED:
        ms = int((time.time() - start) * 1000)
        await log_interaction(
            session_id=session_id,
            question=message,
            answer=safety.safe_response,
            outcome="blocked",
            retrieval_score=None,
            retrieved_doc_ids=None,
            latency_ms=ms,
            price_check_passed=None,
            db=db,
        )
        return {
            "session_id":     session_id,
            "reply":          safety.safe_response,
            "outcome":        "blocked",
            "interaction_id": None,
        }

    # ── QUERY UNDERSTANDING ─────────────────────────────────────────────
    # Single LLM call that extracts BOTH intent AND structured metadata.
    # Returns: intent (GREETING/INTRO/QUESTION) + category, diet_type,
    # product_name, query_type, dynamic top_k.
    query_ctx = await understand_query(message)

    if query_ctx.intent in (UserIntent.GREETING, UserIntent.INTRO):
        # Generate a warm, varied response using the intent-specific prompt.
        # No retrieval needed — saves ~200-400ms and Pinecone quota.
        reply = await generate_intent_response(query_ctx.intent, message)

        # If generation failed → fall through to RAG pipeline as fallback
        if reply is not None:
            # Store in session memory so the LLM has greeting context
            await add_messages(session_id, message, reply)

            ms = int((time.time() - start) * 1000)
            iid = await log_interaction(
                session_id=session_id,
                question=message,
                answer=reply,
                outcome="answered",
                retrieval_score=1.0,
                retrieved_doc_ids=[query_ctx.intent.value],
                latency_ms=ms,
                price_check_passed=True,
                db=db,
            )
            return {
                "session_id":     session_id,
                "reply":          reply,
                "outcome":        "answered",
                "interaction_id": iid,
            }

        # If we reach here, intent generation failed.
        # Fall through to RAG pipeline — it can still produce a reasonable answer.
        logger.warning("intent.fallback_to_rag", extra={
            "intent": query_ctx.intent.value, "session_id": session_id,
        })

    # ── SMART RETRIEVAL ───────────────────────────────────────────────
    # Uses query understanding metadata to build Pinecone filters.
    # Example: "non-veg pickles?" → filter={is_veg: false, category: pickle}
    # Dynamic top_k: LLM decides how many docs to fetch based on query breadth.
    pinecone_filter = build_pinecone_filter(query_ctx)
    query_embedding = embed_query(message)
    retrieved_docs  = await retrieve(
        query_embedding,
        top_k=query_ctx.top_k,
        filter=pinecone_filter,
    )

    top_score = retrieved_docs[0]["score"] if retrieved_docs else None

    # ── OUTCOME 2: ABSTAIN (no relevant context) ───────────────────────────
    if not retrieved_docs:
        ms = int((time.time() - start) * 1000)
        iid = await log_interaction(
            session_id=session_id,
            question=message,
            answer=ABSTAIN_RESPONSE,
            outcome="abstained",
            retrieval_score=top_score,
            retrieved_doc_ids=None,
            latency_ms=ms,
            price_check_passed=None,
            db=db,
        )
        return {
            "session_id":     session_id,
            "reply":          ABSTAIN_RESPONSE,
            "outcome":        "abstained",
            "interaction_id": iid,
        }

    # ── GENERATION ─────────────────────────────────────────────────────────
    context  = format_retrieved_docs(retrieved_docs)
    history  = await get_history(session_id)

    messages = [{"role": "system", "content": build_system_prompt(context)}]
    messages += history
    messages.append({"role": "user", "content": message})

    response_text = await generate(messages)

    # ── OUTCOME 3: UNAVAILABLE (Groq failed) ───────────────────────────────
    if response_text is None:
        ms = int((time.time() - start) * 1000)
        doc_ids = [doc["doc_id"] for doc in retrieved_docs] if retrieved_docs else None
        iid = await log_interaction(
            session_id=session_id,
            question=message,
            answer=UNAVAILABLE_RESPONSE,
            outcome="unavailable",
            retrieval_score=top_score,
            retrieved_doc_ids=doc_ids,
            latency_ms=ms,
            price_check_passed=None,
            db=db,
        )
        return {
            "session_id":     session_id,
            "reply":          UNAVAILABLE_RESPONSE,
            "outcome":        "unavailable",
            "interaction_id": iid,
        }

    # ── PRICE VERIFICATION ─────────────────────────────────────────────────
    price_ok, price_reason = await verify_prices(response_text, db)

    if not price_ok:
        logger.warning("pipeline.price_check_failed", extra={
            "reason": price_reason, "session_id": session_id
        })
        # Do not send wrong price to user — redirect to WhatsApp
        safe_reply = (
            f"For accurate pricing, please check our website or "
            f"WhatsApp us at {settings.WHATSAPP_NUMBER}."
        )
        ms = int((time.time() - start) * 1000)
        doc_ids = [doc["doc_id"] for doc in retrieved_docs] if retrieved_docs else None
        iid = await log_interaction(
            session_id=session_id,
            question=message,
            answer=safe_reply,
            outcome="price_check_failed",
            retrieval_score=top_score,
            retrieved_doc_ids=doc_ids,
            latency_ms=ms,
            price_check_passed=False,
            db=db,
        )
        return {
            "session_id":     session_id,
            "reply":          safe_reply,
            "outcome":        "price_check_failed",
            "interaction_id": iid,
        }

    # ── OUTCOME 1: ANSWERED ────────────────────────────────────────────────
    await add_messages(session_id, message, response_text)

    ms = int((time.time() - start) * 1000)
    doc_ids = [doc["doc_id"] for doc in retrieved_docs] if retrieved_docs else None
    iid = await log_interaction(
        session_id=session_id,
        question=message,
        answer=response_text,
        outcome="answered",
        retrieval_score=top_score,
        retrieved_doc_ids=doc_ids,
        latency_ms=ms,
        price_check_passed=True,
        db=db,
    )

    return {
        "session_id":     session_id,
        "reply":          response_text,
        "outcome":        "answered",
        "interaction_id": iid,
    }
