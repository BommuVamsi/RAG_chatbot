# Cloud embedding via Pinecone Inference API.
#
# WHY CLOUD INSTEAD OF LOCAL:
#   Local embedding (SentenceTransformer) needs ~2GB of PyTorch + model download.
#   Pinecone Inference does the same thing via one HTTP call — no local GPU/CPU needed.
#   Same Pinecone API key you already have handles both vector DB and embeddings.
#
# TWO FUNCTIONS, TWO INPUT TYPES:
#   embed_query()     → input_type="query"   → optimized for search queries
#   embed_documents() → input_type="passage"  → optimized for document indexing
#   Using the correct input_type matters: the model applies different
#   internal transformations for queries vs documents to improve retrieval.

import logging
from pinecone import Pinecone
from app.config import settings

logger = logging.getLogger(__name__)

# Reuse a single Pinecone client instance across calls.
# WHY global: Creating a new Pinecone() client on every embed call
# would re-authenticate each time. This way we authenticate once.
_pc: Pinecone | None = None


def _get_client() -> Pinecone:
    """Lazy-initialize the Pinecone client (same API key as the vector store)."""
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    return _pc


def embed_query(text: str) -> list[float]:
    """
    Embed a single user query for search.

    Uses input_type="query" — tells the model this is a search query,
    not a document. The model adjusts its internal weights to produce
    vectors optimized for finding relevant documents.

    Args:
        text: The user's raw question, e.g. "do you have non-veg pickles?"

    Returns:
        A list of 768 floats (the embedding vector).

    Raises:
        Exception: If the Pinecone Inference API is unreachable.
        We let this propagate — the caller (chat.py) decides how to handle it.
    """
    pc = _get_client()

    # pc.inference.embed() returns a list of EmbeddingObject.
    # We pass a single text, so result[0] is our embedding.
    result = pc.inference.embed(
        model=settings.PINECONE_EMBED_MODEL,
        inputs=[text],
        parameters={
            "input_type": "query",
            "truncate": "END",       # if text exceeds model's max tokens, cut from end
            "dimension": 768,        # match existing Pinecone index dimension
        },
    )

    return result.data[0].values


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Embed a batch of documents for indexing into Pinecone.

    Uses input_type="passage" — tells the model these are documents
    to be stored and searched against (not queries).

    Args:
        texts: List of document texts to embed.

    Returns:
        List of embedding vectors (each is 768 floats).
    """
    pc = _get_client()

    result = pc.inference.embed(
        model=settings.PINECONE_EMBED_MODEL,
        inputs=texts,
        parameters={
            "input_type": "passage",
            "truncate": "END",
            "dimension": 768,
        },
    )

    # result.data is a list of EmbeddingObject, one per input text.
    # Each has a .values attribute containing the float vector.
    return [item.values for item in result.data]


def is_embedder_healthy() -> bool:
    """
    Quick health check: embed a tiny string to verify Pinecone Inference is reachable.
    Used by the /health endpoint.

    Returns True if the API responds, False otherwise.
    """
    try:
        result = embed_query("health check")
        return len(result) == 768
    except Exception as e:
        logger.error("embedder.health_check_failed", extra={"error": str(e)})
        return False
