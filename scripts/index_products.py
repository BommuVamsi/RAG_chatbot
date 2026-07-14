# scripts/index_products.py
#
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


