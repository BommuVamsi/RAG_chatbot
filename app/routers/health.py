# Health check — tells you exactly which service is failing.

import time
import logging
from fastapi import APIRouter

router = APIRouter()
logger = logging.getLogger(__name__)

@router.get("/health")
async def health():
    checks = {}

    # Pinecone
    try:
        from app.retrieval.pinecone_store import get_index
        start = time.time()
        get_index().describe_index_stats()
        checks["pinecone"] = {"status": "ok", "ms": int((time.time()-start)*1000)}
    except Exception as e:
        checks["pinecone"] = {"status": "error", "error": str(e)}

    # Groq
    try:
        from groq import AsyncGroq
        from app.config import settings
        start = time.time()
        client = AsyncGroq(api_key=settings.GROQ_API_KEY)
        await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=3, timeout=5
        )
        checks["groq"] = {"status": "ok", "ms": int((time.time()-start)*1000)}
    except Exception as e:
        checks["groq"] = {"status": "error", "error": str(e)}

    # Neon DB
    try:
        from app.database.session import AsyncSessionLocal
        from sqlalchemy import text
        start = time.time()
        async with AsyncSessionLocal() as s:
            await s.execute(text("SELECT 1"))
        checks["database"] = {"status": "ok", "ms": int((time.time()-start)*1000)}
    except Exception as e:
        checks["database"] = {"status": "error", "error": str(e)}

    # Redis
    try:
        from app.memory.session_store import _get_redis
        redis = await _get_redis()
        start = time.time()
        await redis.ping()
        checks["redis"] = {"status": "ok", "ms": int((time.time()-start)*1000)}
    except Exception as e:
        checks["redis"] = {"status": "error", "error": str(e)}

    # Cloud Embedder (Pinecone Inference API)
    try:
        from app.retrieval.embedder import is_embedder_healthy
        start = time.time()
        healthy = is_embedder_healthy()
        checks["embedder"] = {
            "status": "ok" if healthy else "error",
            "type": "pinecone_inference",
            "ms": int((time.time()-start)*1000),
        }
    except Exception as e:
        checks["embedder"] = {"status": "error", "error": str(e)}

    overall = all(v.get("status") == "ok" for v in checks.values())
    return {
        "status":   "healthy" if overall else "degraded",
        "services": checks,
    }

@router.get("/health/live")
async def liveness():
    """Process is alive. Used by Render to know the app started."""
    return {"status": "alive"}
