# Queries Pinecone for relevant documents.
#
# SMART RETRIEVAL:
#   Uses metadata filters from query understanding to narrow results.
#   For example: category="pickle" + diet_type="non_veg" → only non-veg pickle docs.
#   Falls back to unfiltered search if no filters are provided.
#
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


def build_pinecone_filter(query_ctx) -> dict | None:
    """
    Convert QueryContext metadata into Pinecone metadata filters.

    Pinecone filter syntax: https://docs.pinecone.io/guides/data/filter-with-metadata
    Uses $and to combine multiple conditions.

    Returns None if no filters are applicable (falls back to unfiltered search).

    WHY filters matter:
        Without filters: "non-veg pickles?" → Pinecone might return 3 veg pickle docs
        With filters:    "non-veg pickles?" → Pinecone only searches non-veg docs → precise results
    """
    # Import here to avoid circular imports
    # (QueryContext is in app.intent, which imports from app.config)
    from app.intent.intent_classifier import QueryContext

    if not isinstance(query_ctx, QueryContext):
        return None

    conditions = []

    # ── Category filter ────────────────────────────────────────────────
    # "what sweets do you have?" → only search sweet docs
    if query_ctx.category:
        conditions.append({"category": {"$eq": query_ctx.category}})

    # ── Diet type filter ───────────────────────────────────────────────
    # "non-veg options?" → only non-veg products
    if query_ctx.diet_type == "veg":
        conditions.append({"is_veg": {"$eq": True}})
    elif query_ctx.diet_type == "non_veg":
        conditions.append({"is_veg": {"$eq": False}})

    # ── Query type routing ─────────────────────────────────────────────
    # Broad queries (catalog, recommendation) → prefer catalog summary docs
    # These docs have type="catalog" in their metadata
    if query_ctx.query_type in ("catalog", "recommendation"):
        conditions.append({"type": {"$in": ["catalog", "product_overview"]}})

    # If no conditions were added, return None (unfiltered search)
    if not conditions:
        return None

    # Combine with $and if multiple conditions
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


async def retrieve(
    query_embedding: list[float],
    top_k: int | None = None,
    filter: dict | None = None,
) -> list[dict]:
    """
    Query Pinecone for the most relevant documents.

    Args:
        query_embedding: Vector representation of the user's query.
        top_k:           Number of results to request (default from settings).
                         Set dynamically by query understanding based on query breadth.
        filter:          Pinecone metadata filter dict (from build_pinecone_filter).
                         If None, does unfiltered semantic search.

    Returns a list of dicts: [{text, score, doc_id, metadata}]
    Returns [] if nothing relevant is found OR if Pinecone is down.

    WHY this function never raises:
    The caller decides what to do when retrieval fails.
    This function's job is only to fetch — not to decide behaviour.
    Raising here would require try/catch in every caller.
    """
    effective_top_k = top_k or settings.PINECONE_TOP_K

    try:
        index = get_index()

        # Build query kwargs
        query_kwargs = {
            "vector": query_embedding,
            "top_k": effective_top_k,
            "include_metadata": True,
        }

        # Add metadata filter if provided
        # WHY conditional: Pinecone throws an error if filter={} or filter=None
        # is passed explicitly. Only add the key if we have real filters.
        if filter:
            query_kwargs["filter"] = filter
            logger.info("retrieval.filtered_query", extra={
                "filter": str(filter),
                "top_k": effective_top_k,
            })

        results = index.query(**query_kwargs)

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
            # If filtered search returned nothing, try once more WITHOUT filters.
            # WHY: The filter might be too restrictive. Better to return
            # some results than abstain. The LLM can still give a useful answer
            # from loosely related docs.
            if filter:
                logger.info("retrieval.filter_fallback", extra={
                    "filter": str(filter),
                    "reason": "no_results_with_filter",
                })
                return await retrieve(query_embedding, top_k=effective_top_k, filter=None)

            logger.info("retrieval.no_relevant_docs", extra={
                "top_score": results["matches"][0]["score"] if results["matches"] else 0,
                "threshold": settings.PINECONE_MIN_SCORE,
            })

        return relevant

    except Exception as e:
        # Log as error so LangSmith/alerting catches it
        logger.error("retrieval.pinecone_failed", extra={"error": str(e)})
        return []   # caller will produce Outcome 3 (unavailable)
