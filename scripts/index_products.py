# PURPOSE: Read all active products from Neon DB → convert to text chunks
#          → generate embeddings → upsert into Pinecone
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
from sqlalchemy import select, text

from app.config import settings
from app.database.session import AsyncSessionLocal
from app.database.models import Product, ProductVariant

# ── Constants ──────────────────────────────────────────────────────────────

HASH_FILE       = "data/.index_hashes.json"   # tracks which docs are indexed
BATCH_SIZE      = 32                           # embed this many texts at once
UPSERT_BATCH    = 100                          # Pinecone max upsert batch size
FORCE_REINDEX   = os.environ.get("FORCE_REINDEX", "false").lower() == "true"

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


# ── Document builders ──────────────────────────────────────────────────────

def build_variant_doc(product: Product, variant: ProductVariant) -> dict:
    """
    One document per product variant (each weight/price combo).
    WHY per variant: If user asks "is mango pickle 500g in stock?",
    we want to retrieve the specific 500g document, not the full product.
    Granular chunks = more precise retrieval.
    """
    stock_text = "in stock" if variant.in_stock else "OUT OF STOCK — not available"

    text_content = (
        f"Product: {product.name}\n"
        f"Tagline: {product.tagline or ''}\n"
        f"Category: {product.category}\n"
        f"Type: {'Vegetarian' if product.is_veg else 'Non-Vegetarian'}\n"
        f"Size: {variant.weight_grams}g\n"
        f"Price: Rs.{variant.price}\n"
        f"Availability: {stock_text}\n"
        f"Description: {product.description or ''}\n"
        f"Ingredients: {product.ingredients or ''}\n"
        f"Shelf life: {product.shelf_life or ''}\n"
        f"Storage: {product.storage or ''}"
    ).strip()

    return {
        "id":       f"product_{product.id}_{variant.weight_grams}g",
        "text":     text_content,
        "metadata": {
            "type":         "product_variant",
            "product_id":   product.id,
            "product_name": product.name,
            "category":     product.category or "",
            "is_veg":       product.is_veg,
            "weight_grams": variant.weight_grams,
            "price":        float(variant.price),
            "in_stock":     variant.in_stock,
        },
    }


def build_overview_doc(product: Product, variants: list[ProductVariant]) -> dict:
    """
    One overview document per product (all variants summarised).
    WHY: Some questions ("what sizes does mango pickle come in?") need
    a view across all variants, not just one.
    """
    all_variants = ", ".join(
        f"{v.weight_grams}g at Rs.{v.price} "
        f"({'in stock' if v.in_stock else 'OUT OF STOCK'})"
        for v in sorted(variants, key=lambda v: v.weight_grams)
    )

    text_content = (
        f"Product overview: {product.name}\n"
        f"Tagline: {product.tagline or ''}\n"
        f"Category: {product.category}\n"
        f"Type: {'Vegetarian' if product.is_veg else 'Non-Vegetarian'}\n"
        f"Available sizes: {all_variants}\n"
        f"Description: {product.description or ''}"
    ).strip()

    return {
        "id":       f"overview_{product.id}",
        "text":     text_content,
        "metadata": {
            "type":         "product_overview",
            "product_id":   product.id,
            "product_name": product.name,
            "category":     product.category or "",
            "is_veg":       product.is_veg,
        },
    }


def build_faq_docs() -> list[dict]:
    """
    Load FAQs from data/faqs.json.
    Falls back to empty list if file does not exist.
    """
    faq_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "faqs.json"
    )
    if not os.path.exists(faq_file):
        print("  data/faqs.json not found — skipping FAQs")
        return []

    with open(faq_file) as f:
        faqs = json.load(f)

    docs = []
    for i, faq in enumerate(faqs):
        text_content = f"Question: {faq['question']}\nAnswer: {faq['answer']}"
        docs.append({
            "id":       f"faq_{i}",
            "text":     text_content,
            "metadata": {"type": "faq"},
        })
    return docs


def build_policy_docs() -> list[dict]:
    """
    Load policies from data/policies.json.
    Falls back to empty list if file does not exist.
    """
    policy_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "policies.json"
    )
    if not os.path.exists(policy_file):
        print("  data/policies.json not found — skipping policies")
        return []

    with open(policy_file) as f:
        policies = json.load(f)

    docs = []
    for i, policy in enumerate(policies):
        text_content = f"Topic: {policy['topic']}\n{policy['content']}"
        docs.append({
            "id":       f"policy_{i}",
            "text":     text_content,
            "metadata": {"type": "policy", "topic": policy.get("topic", "")},
        })
    return docs


def build_about_docs() -> list[dict]:
    """
    Load brand story, process, and core values from data/about.json.
    Falls back to empty list if file does not exist.
    """
    about_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "about.json"
    )
    if not os.path.exists(about_file):
        print("  data/about.json not found — skipping about section")
        return []

    with open(about_file) as f:
        items = json.load(f)

    docs = []
    for i, item in enumerate(items):
        text_content = f"Topic: {item['topic']}\n{item['content']}"
        docs.append({
            "id":       f"about_{i}",
            "text":     text_content,
            "metadata": {"type": "about", "topic": item.get("topic", "")},
        })
    return docs


def build_category_docs(products: list[Product]) -> list[dict]:
    """
    Build summary documents for each category (pickles, sweets, snacks).
    WHY: When users ask category-level questions like "what sweets are available?"
    or "list all snacks", retrieving a category summary document gives the LLM
    the complete list of available items in that category.
    """
    categories: dict[str, list[str]] = {}
    for p in products:
        cat = (p.category or "other").strip().lower()
        categories.setdefault(cat, []).append(p.name)

    cat_docs = []
    for cat_name, product_names in categories.items():
        doc_id = f"category_{cat_name}"
        title = cat_name.capitalize()
        text_content = (
            f"Category: {title}s / {title} Items / List of {title}s\n"
            f"Available {title} Products: {', '.join(product_names)}\n"
            f"Umadevi Pickles offers the following authentic traditional homemade {cat_name} items: {', '.join(product_names)}."
        )
        cat_docs.append({
            "id": doc_id,
            "text": text_content,
            "metadata": {
                "type": "category_summary",
                "category": cat_name,
            }
        })
    return cat_docs


# ── Database fetch ─────────────────────────────────────────────────────────

async def fetch_all_documents() -> list[dict]:
    """
    Read all active products and their variants from Neon.
    Returns list of document dicts ready for embedding.
    """
    print("Fetching products from Neon database...")
    documents = []

    async with AsyncSessionLocal() as db:
        # Fetch all active products with their variants
        result = await db.execute(
            select(Product)
            .where(Product.is_active == True)
            .order_by(Product.name)
        )
        products = result.scalars().all()

        if not products:
            print("  WARNING: No active products found in database.")
            print("  Make sure you have run the seed script first.")
            return []

        for product in products:
            # Fetch variants for this product
            variant_result = await db.execute(
                select(ProductVariant)
                .where(ProductVariant.product_id == product.id)
                .order_by(ProductVariant.weight_grams)
            )
            variants = variant_result.scalars().all()

            if not variants:
                print(f"  WARNING: Product '{product.name}' has no variants — skipping")
                continue

            # One doc per variant
            for variant in variants:
                documents.append(build_variant_doc(product, variant))

            # One overview doc per product
            documents.append(build_overview_doc(product, list(variants)))

        category_docs = build_category_docs(list(products))
        print(f"  Found {len(products)} products -> built {len(documents)} product documents + {len(category_docs)} category summaries")

    # Add FAQs, policies, and About/Brand story (from JSON files)
    faq_docs    = build_faq_docs()
    policy_docs = build_policy_docs()
    about_docs  = build_about_docs()
    print(f"  FAQs: {len(faq_docs)} | Policies: {len(policy_docs)} | About/Story: {len(about_docs)}")

    return documents + category_docs + faq_docs + policy_docs + about_docs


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


# -- Main indexing function -------------------------------------------------

async def index_all() -> None:
    start_time = time.time()

    print("\n-- Umadevi Pickles: Pinecone Indexer --------------------------\n")

    # Step 1: Load all documents from DB + JSON files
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