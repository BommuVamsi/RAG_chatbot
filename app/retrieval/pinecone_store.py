# Queries Pinecone for relevant documents.
# CRITICAL DESIGN DECISION:
#   If similarity < PINECONE_MIN_SCORE → return [] (no results)
#   The caller (pipeline) MUST treat [] as "abstain" not "hallucinate"

import logging
from pinecone import Pinecone
from app.config import settings

logger = logging.getLogger(__name__)
_index = None

def get_index():
    global _index
    if _index is None:
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        _index = pc.Index(settings.PINECONE_INDEX_NAME)
    return _index

async def retrieve(query_embedding: list[float]) -> list[dict]:
    """
    Query Pinecone for the most relevant documents.

    Returns a list of dicts: [{text, score, doc_id, metadata}]
    Returns [] if nothing relevant is found OR if Pinecone is down.

    WHY this function never raises:
    The caller decides what to do when retrieval fails.
    This function's job is only to fetch — not to decide behaviour.
    Raising here would require try/catch in every caller.
    """
    try:
        index = get_index()
        results = index.query(
            vector=query_embedding,
            top_k=settings.PINECONE_TOP_K,
            include_metadata=True,
        )

        # Filter below minimum score threshold
        # WHY: A score of 0.60 means "kinda similar" not "relevant answer"
        # Answering from weakly related context = hallucination risk
        relevant = [
            {
                "text":     match["metadata"].get("text", ""),
                "score":    round(match["score"], 3),
                "doc_id":   match["id"],
                "metadata": match["metadata"],
            }
            for match in results["matches"]
            if match["score"] >= settings.PINECONE_MIN_SCORE
        ]

        if not relevant:
            logger.info("retrieval.no_relevant_docs", extra={
                "top_score": results["matches"][0]["score"] if results["matches"] else 0,
                "threshold": settings.PINECONE_MIN_SCORE,
            })

        return relevant

    except Exception as e:
        # Log as error so LangSmith/alerting catches it
        logger.error("retrieval.pinecone_failed", extra={"error": str(e)})
        return []   # caller will produce Outcome 3 (unavailable)
