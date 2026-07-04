# Redis-backed conversation memory.
# If Redis is unavailable → operate stateless (no memory).
# WHY stateless fallback instead of in-memory dict:
#   In-memory dict gives DIFFERENT history to different server instances.
#   With Render running multiple workers, this causes inconsistency.
#   Stateless is worse UX but correct behaviour.
#   Stage 2 adds proper Redis failover.

import json
import logging
from app.config import settings

logger = logging.getLogger(__name__)
_redis = None

async def _get_redis():
    global _redis
    if _redis is None:
        try:
            from upstash_redis.asyncio import Redis
            _redis = Redis(
                url=settings.UPSTASH_REDIS_REST_URL,
                token=settings.UPSTASH_REDIS_REST_TOKEN,
            )
        except Exception as e:
            logger.warning("session.redis_init_failed", extra={"error": str(e)})
    return _redis

async def get_history(session_id: str) -> list[dict]:
    redis = await _get_redis()
    if not redis:
        return []   # stateless — no history available

    try:
        data = await redis.get(f"session:{session_id}")
        if data:
            await redis.expire(f"session:{session_id}", settings.SESSION_TTL_SECONDS)
            return json.loads(data)
        return []
    except Exception as e:
        logger.warning("session.get_failed", extra={"error": str(e)})
        return []

async def add_messages(
    session_id: str, user_msg: str, assistant_msg: str
) -> None:
    redis = await _get_redis()
    if not redis:
        return   # stateless — silently skip

    try:
        history = await get_history(session_id)
        history.extend([
            {"role": "user",      "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ])
        # Keep only last MAX_SESSION_MESSAGES
        history = history[-settings.MAX_SESSION_MESSAGES:]
        await redis.setex(
            f"session:{session_id}",
            settings.SESSION_TTL_SECONDS,
            json.dumps(history),
        )
    except Exception as e:
        logger.warning("session.set_failed", extra={"error": str(e)})
