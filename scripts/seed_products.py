# Inserts product data from data/products.json into Neon DB.
# Run this ONCE after alembic upgrade head.
# Running again is safe — uses upsert (insert or update).
# After seeding, run: python scripts/index_products.py to push the data into Pinecone.

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.database.session import AsyncSessionLocal, engine
from app.database.base import Base
from app.database.models import Product, ProductVariant

# ── Data loading ───────────────────────────────────────────────────────────

DATA_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "products.json",
)


def load_products() -> list[dict]:
    """
    Read product catalog from data/products.json.
    WHY JSON file instead of hardcoding:
      - Separates data from logic (single-responsibility principle).
      - The JSON file is the single source of truth shared with the frontend.
      - Adding/editing products means editing JSON, not Python code.
      - Easier to validate, diff, and review in PRs.
    """
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: {DATA_FILE} not found. Create it first.")
        sys.exit(1)

    with open(DATA_FILE, encoding="utf-8") as f:
        products = json.load(f)

    print(f"Loaded {len(products)} products from {DATA_FILE}")
    return products


# ── Seed function ──────────────────────────────────────────────────────────

async def seed() -> None:
    print("\n-- Umadevi Pickles: Database Seeder ---------------------------\n")

    # Auto-create tables in database if they don't exist
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Database tables verified / created.")

    products_data = load_products()

    async with AsyncSessionLocal() as db:
        products_created  = 0
        products_updated  = 0
        variants_upserted = 0

        for product_data in products_data:
            # Separate variants from product fields
            variants = product_data.pop("variants")

            # Upsert product — insert if not exists, update if exists
            # WHY upsert: Running the seed script twice should be safe.
            # It updates existing rows instead of failing on duplicate IDs.
            stmt = (
                pg_insert(Product)
                .values(**product_data)
                .on_conflict_do_update(
                    index_elements=["id"],
                    set_={k: v for k, v in product_data.items() if k != "id"},
                )
            )
            result = await db.execute(stmt)
            if result.rowcount == 1:
                products_created += 1
                print(f"  Created: {product_data['name']}")
            else:
                products_updated += 1
                print(f"  Updated: {product_data['name']}")

            # Upsert each variant
            for variant_data in variants:
                vstmt = (
                    pg_insert(ProductVariant)
                    .values(product_id=product_data["id"], **variant_data)
                    .on_conflict_do_update(
                        index_elements=["id"],
                        set_={k: v for k, v in variant_data.items() if k != "id"},
                    )
                )
                await db.execute(vstmt)
                variants_upserted += 1

        await db.commit()

    print(f"\n[OK] Seeding complete")
    print(f"   Products created:  {products_created}")
    print(f"   Products updated:  {products_updated}")
    print(f"   Variants upserted: {variants_upserted}")
    print(f"\nNext step: python scripts/index_products.py")


if __name__ == "__main__":
    asyncio.run(seed())
