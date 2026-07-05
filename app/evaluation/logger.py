# Stores every chat interaction in Neon for later analysis.
# If the DB insert fails → log the error but DO NOT fail the request.
# The user should always receive a response even if logging breaks.

import logging
from sqlalchemy.ext.asyncio import AsyncSession
from app.database.models import ChatInteraction

logger = logging.getLogger(__name__)


async def log_interaction(
    session_id:         str,
    question:           str,
    answer:             str,
    outcome:            str,
    retrieval_score:    float | None,
    retrieved_doc_ids:  list[str] | None,
    latency_ms:         int | None,
    price_check_passed: bool | None,
    db:                 AsyncSession,
) -> int | None:
    """
    Log one interaction. Returns the row ID for feedback reference.
    Returns None if logging fails (non-critical).
    """
    try:
        row = ChatInteraction(
            session_id=session_id,
            question=question[:2000],      # truncate very long questions
            answer=answer[:5000],
            outcome=outcome,
            retrieval_score=retrieval_score,
            retrieved_doc_ids=retrieved_doc_ids,
            latency_ms=latency_ms,
            price_check_passed=price_check_passed,
        )
        db.add(row)
        await db.commit()
        await db.refresh(row)
        return row.id
    except Exception as e:
        logger.error("evaluation.log_failed", extra={"error": str(e)})
        try:
            await db.rollback()
        except Exception:
            pass   # rollback itself can fail if connection is dead
        return None


async def record_feedback(interaction_id: int, is_positive: bool, db: AsyncSession) -> None:
    """
    Record feedback on a previous interaction.
    """
    try:
        row = await db.get(ChatInteraction, interaction_id)
        if row:
            row.feedback = "positive" if is_positive else "negative"
            await db.commit()
    except Exception as e:
        logger.error("evaluation.feedback_failed", extra={"error": str(e)})
        await db.rollback()
