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

