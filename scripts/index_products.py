# PURPOSE: Generic indexing pipeline for Umadevi Pickles knowledge base.
#          Discovers all document builders → collects documents → embeds → upserts to Pinecone.
#
# ARCHITECTURE:
#   This pipeline knows NOTHING about specific document types.
#   Each document source is a builder plugin in scripts/builders/.
#   Adding a new document type = add one new builder file. Zero changes here.
#
# WHEN TO RUN:
#   1. First time setup (populates Pinecone from scratch)
#   2. After any product/price/stock change via admin API
#   3. Manually: python scripts/index_products.py
#   4. Via GitHub Actions: index.yml workflow (workflow_dispatch)
#
# SMART HASHING:
#   Each document gets an MD5 hash of its text content.
#   On re-run, only documents whose hash changed are re-indexed.
#   Unchanged documents are skipped — saves Pinecone write quota.
#
# HOW TO RUN:
#   From project root:
#   python scripts/index_products.py
#
#   With force re-index (ignore hashes, re-index everything):
#   FORCE_REINDEX=true python scripts/index_products.py

import asyncio
import hashlib
import json
import os
import sys
import time

# Add project root to path so app imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from sqlalchemy import select

from app.config import settings
from app.database.session import AsyncSessionLocal
from app.database.models import Product, ProductVariant

from scripts.builders import get_all_builders
from scripts.builders.base import BuildContext

# ── Constants ──────────────────────────────────────────────────────────────

HASH_FILE       = "data/.index_hashes.json"   # tracks which docs are indexed
BATCH_SIZE      = 32                           # embed this many texts at once
UPSERT_BATCH    = 100                          # Pinecone max upsert batch size
FORCE_REINDEX   = os.environ.get("FORCE_REINDEX", "false").lower() == "true"
PROJECT_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(PROJECT_ROOT, "data")

# ── Helpers ────────────────────────────────────────────────────────────────

def compute_hash(text_content: str) -> str:
    """
    MD5 fingerprint of a document's text.
    Same content → same hash.
    Different content (e.g. price changed) → different hash → re-index.
    """
    return hashlib.md5(text_content.encode("utf-8")).hexdigest()


def load_hashes() -> dict[str, str]:
    """Load previously stored hashes. Returns empty dict on first run."""
    if FORCE_REINDEX:
        print("FORCE_REINDEX=true — ignoring stored hashes, re-indexing everything")
        return {}
    if not os.path.exists(HASH_FILE):
        return {}
    with open(HASH_FILE) as f:
        return json.load(f)


def save_hashes(hashes: dict[str, str]) -> None:
    """Persist hashes so next run knows what's already indexed."""
    os.makedirs(os.path.dirname(HASH_FILE), exist_ok=True)
    with open(HASH_FILE, "w") as f:
        json.dump(hashes, f, indent=2)


# ── Build context from DB ─────────────────────────────────────────────────

async def create_build_context() -> BuildContext:
    """
    Fetch all products and variants from the DB once.
    This shared context is passed to all builders so they don't
    duplicate DB queries.
    """
    print("Fetching products from Neon database...")

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Product)
            .where(Product.is_active == True)
            .order_by(Product.name)
        )
        products = result.scalars().all()

        if not products:
            print("  WARNING: No active products found in database.")
            print("  Make sure you have run the seed script first.")
            return BuildContext(data_dir=DATA_DIR)

        # Fetch variants for each product
        product_variants_map = {}
        for product in products:
            variant_result = await db.execute(
                select(ProductVariant)
                .where(ProductVariant.product_id == product.id)
                .order_by(ProductVariant.weight_grams)
            )
            variants = variant_result.scalars().all()
            if variants:
                product_variants_map[product.id] = list(variants)

        print(f"  Found {len(products)} products with {len(product_variants_map)} variant groups")

    return BuildContext(
        products=products,
        product_variants_map=product_variants_map,
        data_dir=DATA_DIR,
    )


# ── Document collection (plugin-based) ────────────────────────────────────

async def fetch_all_documents() -> list[dict]:
    """
    Run all registered builders and collect documents.

    This function knows NOTHING about specific document types.
    It discovers builders via get_all_builders() and runs each one.
    """
    context = await create_build_context()
    builders = get_all_builders()

    print(f"\nRunning {len(builders)} builders:")
    all_docs = []

    for builder in builders:
        docs = await builder.build(context)
        print(f"  {builder.name}: {len(docs)} documents")
        all_docs.extend(docs)

    print(f"\nTotal documents: {len(all_docs)}")
    return all_docs


# ── Pinecone setup ─────────────────────────────────────────────────────────

def ensure_index_exists(pc: Pinecone) -> None:
    """
    Create the Pinecone index if it does not already exist.
    Uses Serverless spec (free tier, auto-scales).
    Dimension 768 matches nomic-embed-text-v1 output size.
    Metric cosine = best for semantic similarity on normalized embeddings.
    """
    existing = [idx.name for idx in pc.list_indexes()]

    if settings.PINECONE_INDEX_NAME in existing:
        print(f"  Index '{settings.PINECONE_INDEX_NAME}' already exists — skipping creation")
        return

    print(f"  Creating index '{settings.PINECONE_INDEX_NAME}'...")
    pc.create_index(
        name=settings.PINECONE_INDEX_NAME,
        dimension=768,          # nomic-embed-text-v1 produces 768-dim vectors
        metric="cosine",        # cosine similarity on normalized vectors
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"  # only region available on free tier
        ),
    )

    # Wait for index to be ready
    print("  Waiting for index to be ready...", end="", flush=True)
    while True:
        status = pc.describe_index(settings.PINECONE_INDEX_NAME).status
        if status.get("ready"):
            print(" ready.")
            break
        print(".", end="", flush=True)
        time.sleep(2)


# ── Main indexing function ─────────────────────────────────────────────────

async def index_all() -> None:
    start_time = time.time()

    print("\n-- Umadevi Pickles: Pinecone Indexer --------------------------\n")

    # Step 1: Load all documents via plugin builders
    all_docs = await fetch_all_documents()

    if not all_docs:
        print("No documents to index. Exiting.")
        return

    # Step 2: Determine which documents need re-indexing
    stored_hashes  = load_hashes()
    new_hashes     = {}
    docs_to_index  = []
    skipped_count  = 0

    for doc in all_docs:
        current_hash = compute_hash(doc["text"])
        new_hashes[doc["id"]] = current_hash

        if stored_hashes.get(doc["id"]) == current_hash:
            skipped_count += 1     # content unchanged → skip
        else:
            docs_to_index.append(doc)   # new or changed → re-index

    print(f"\nDocuments total:    {len(all_docs)}")
    print(f"Unchanged (skip):   {skipped_count}")
    print(f"Changed / new:      {len(docs_to_index)}")

    if not docs_to_index:
        print("\n[OK] Nothing changed. Pinecone is already up to date.")
        save_hashes(new_hashes)
        return

    # Step 3: Load embedding model
    print(f"\nLoading embedding model: {settings.EMBEDDING_MODEL}")
    print("(First run downloads ~270MB — subsequent runs use cache)")
    model = SentenceTransformer(settings.EMBEDDING_MODEL, trust_remote_code=True)
    print("Model ready.")

    # Step 4: Generate embeddings in batches
    print(f"\nGenerating embeddings for {len(docs_to_index)} documents...")
    texts      = [doc["text"] for doc in docs_to_index]
    embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch  = texts[i : i + BATCH_SIZE]
        # Nomic AI requires 'search_document: ' prefix for document embeddings
        prefixed_batch = [f"search_document: {t}" if not t.startswith("search_document:") else t for t in batch]
        batch_embeddings = model.encode(
            prefixed_batch,
            normalize_embeddings=True,  # normalize so cosine similarity is in [0,1]
            show_progress_bar=False,
        ).tolist()
        embeddings.extend(batch_embeddings)
        print(f"  Embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)}")

    # Step 5: Connect to Pinecone and ensure index exists
    print(f"\nConnecting to Pinecone...")
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    ensure_index_exists(pc)
    index = pc.Index(settings.PINECONE_INDEX_NAME)

    # Step 6: Upsert vectors to Pinecone in batches
    print(f"\nUploading {len(docs_to_index)} vectors to Pinecone...")
    vectors = [
        {
            "id":       doc["id"],
            "values":   emb,
            "metadata": {
                **doc["metadata"],
                # Store text in metadata so retrieval returns the actual content
                # WHY: Pinecone query returns metadata — we need text to pass to LLM
                "text": doc["text"],
            },
        }
        for doc, emb in zip(docs_to_index, embeddings)
    ]

    for i in range(0, len(vectors), UPSERT_BATCH):
        batch = vectors[i : i + UPSERT_BATCH]
        index.upsert(vectors=batch)
        print(f"  Upserted {min(i + UPSERT_BATCH, len(vectors))}/{len(vectors)}")

    # Step 7: Save new hashes
    save_hashes(new_hashes)

    # Step 8: Verify
    stats = index.describe_index_stats()
    total_vectors = stats.get("total_vector_count", 0)

    elapsed = round(time.time() - start_time, 1)
    print(f"\n[OK] Done in {elapsed}s")
    print(f"   Indexed: {len(docs_to_index)} documents")
    print(f"   Skipped: {skipped_count} unchanged documents")
    print(f"   Pinecone total vectors: {total_vectors}")
    print(f"   Index: {settings.PINECONE_INDEX_NAME}")


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    asyncio.run(index_all())