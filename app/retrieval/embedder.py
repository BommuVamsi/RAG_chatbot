# Loads the embedding model ONCE at startup.
# WHY ONCE: Loading a 270MB model takes 10 seconds.
# If loaded per request, the first request would time out.

import logging
from sentence_transformers import SentenceTransformer
from app.config import settings

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None

def load_model() -> None:
    """Called once during app startup. Blocks until model is ready."""
    global _model
    logger.info("embedder.loading", extra={"model": settings.EMBEDDING_MODEL})
    _model = SentenceTransformer(
        settings.EMBEDDING_MODEL,
        trust_remote_code=True
        # WHY trust_remote_code: nomic-embed-text requires it.
        # This model is from a trusted source (Nomic AI).
        # In Stage 2, move to a hosted embedding API to remove this risk.
    )
    logger.info("embedder.ready")

def is_model_loaded() -> bool:
    """Check if the embedding model has been loaded into memory."""
    return _model is not None

def embed_query(text: str) -> list[float]:
    """
    Convert a text string into a vector (list of numbers).
    This vector represents the MEANING of the text, not the words.
    Pinecone uses these numbers to find similar content.
    """
    if _model is None:
        raise RuntimeError("Embedding model not loaded. Call load_model() first.")
    
    # Nomic AI requires 'search_query: ' prefix for query embeddings
    clean_text = text.strip()
    query_text = f"search_query: {clean_text}" if not clean_text.startswith("search_query:") else clean_text

    return _model.encode(
        [query_text],
        normalize_embeddings=True  # normalizes to unit vectors (length 1). This is needed for cosine similarity to work properly and is standard practice for text embeddings.
    ).tolist()[0]
