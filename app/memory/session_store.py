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

