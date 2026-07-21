# Inserts your 6 pickle products and their variants into Neon DB.
# Run this ONCE after alembic upgrade head.
# Running again is safe — uses upsert (insert or update).
#
# After seeding, run: python scripts/index_products.py
# to push the data into Pinecone.

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.database.session import AsyncSessionLocal
from app.database.models import Product, ProductVariant

# ── Seed data — matches data/products.json ─────────────────────────────────

PRODUCTS = [
    {
        "id":          "prod-0001",
        "name":        "Andhra Mango Pickle",
        "slug":        "andhra-mango-pickle",
        "category":    "Mango",
        "is_veg":      True,
        "is_active":   True,
        "description": (
            "Made with raw Totapuri mangoes sourced directly from Andhra orchards, "
            "slow-cured in cold-pressed sesame oil with hand-ground spices. "
            "A recipe our family has made for over 40 years."
        ),
        "ingredients": "Raw mango, sesame oil, red chilli, mustard seeds, fenugreek, turmeric, salt",
        "shelf_life":  "12 months (unopened). Use within 3 months after opening.",
        "storage":     "Store in a cool, dry place away from sunlight. Refrigerate after opening.",
        "variants": [
            {"id": "v-0001-250",  "weight_grams": 250,  "price": 120.00, "in_stock": True},
            {"id": "v-0001-500",  "weight_grams": 500,  "price": 220.00, "in_stock": True},
            {"id": "v-0001-1000", "weight_grams": 1000, "price": 400.00, "in_stock": False},
        ],
    },
    {
        "id":          "prod-0002",
        "name":        "Gongura Pachadi",
        "slug":        "gongura-pachadi",
        "category":    "Gongura",
        "is_veg":      True,
        "is_active":   True,
        "description": (
            "Gongura (sorrel leaves) are a Telugu kitchen staple. "
            "Sun-dried and slow-cooked with garlic, dried red chillies, and groundnut oil — "
            "exactly as made in Godavari households for generations."
        ),
        "ingredients": "Gongura leaves, garlic, dry red chilli, groundnut oil, mustard seeds, salt",
        "shelf_life":  "6 months (unopened). Use within 2 months after opening.",
        "storage":     "Store in a cool, dry place. Refrigerate after opening.",
        "variants": [
            {"id": "v-0002-250", "weight_grams": 250, "price": 140.00, "in_stock": True},
            {"id": "v-0002-500", "weight_grams": 500, "price": 260.00, "in_stock": True},
        ],
    },
    {
        "id":          "prod-0003",
        "name":        "Lemon Pickle",
        "slug":        "lemon-pickle",
        "category":    "Lemon",
        "is_veg":      True,
        "is_active":   True,
        "description": (
            "Whole lemons quartered and packed with turmeric, chilli, and salt, "
            "then sun-cured for 21 days. The long curing gives a deep, balanced "
            "sourness that store-bought versions never achieve."
        ),
        "ingredients": "Lemon, sesame oil, red chilli, turmeric, salt, mustard seeds",
        "shelf_life":  "18 months (unopened). Use within 3 months after opening.",
        "storage":     "Store in a cool, dry place. Refrigerate after opening.",
        "variants": [
            {"id": "v-0003-250",  "weight_grams": 250,  "price": 110.00, "in_stock": True},
            {"id": "v-0003-500",  "weight_grams": 500,  "price": 200.00, "in_stock": True},
            {"id": "v-0003-1000", "weight_grams": 1000, "price": 380.00, "in_stock": True},
        ],
    },
    {
        "id":          "prod-0004",
        "name":        "Mixed Vegetable Pickle",
        "slug":        "mixed-vegetable-pickle",
        "category":    "Mixed",
        "is_veg":      True,
        "is_active":   True,
        "description": (
            "Carrot, raw mango, green chilli, cauliflower, and raw turmeric — "
            "all pickled together in mustard oil. A versatile pickle that goes "
            "with everything from rice to parathas."
        ),
        "ingredients": "Carrot, raw mango, green chilli, cauliflower, raw turmeric, mustard oil, spices, salt",
        "shelf_life":  "9 months (unopened). Use within 2 months after opening.",
        "storage":     "Store in a cool, dry place. Refrigerate after opening.",
        "variants": [
            {"id": "v-0004-250", "weight_grams": 250, "price": 130.00, "in_stock": True},
            {"id": "v-0004-500", "weight_grams": 500, "price": 240.00, "in_stock": True},
        ],
    },
    {
        "id":          "prod-0005",
        "name":        "Tomato Pickle",
        "slug":        "tomato-pickle",
        "category":    "Tomato",
        "is_veg":      True,
        "is_active":   True,
        "description": (
            "Ripe country tomatoes cooked down with tamarind, jaggery, and chilli — "
            "a semi-sweet, tangy pickle that is addictive with hot rice and a drop of ghee."
        ),
        "ingredients": "Tomato, tamarind, jaggery, red chilli, sesame oil, mustard, curry leaves, salt",
        "shelf_life":  "3 months refrigerated.",
        "storage":     "Refrigerate immediately. Best within 1 month.",
        "variants": [
            {"id": "v-0005-200", "weight_grams": 200, "price": 100.00, "in_stock": True},
            {"id": "v-0005-400", "weight_grams": 400, "price": 190.00, "in_stock": True},
        ],
    },
    {
        "id":          "prod-0006",
        "name":        "Prawn Pickle",
        "slug":        "prawn-pickle",
        "category":    "Mixed",
        "is_veg":      False,
        "is_active":   True,
        "description": (
            "Sun-dried Kakinada prawns in a fiery blend of red chilli, garlic, "
            "ginger, and sesame oil. Made in small batches. "
            "Pairs best with hot rice or as a side with dal."
        ),
        "ingredients": "Dried prawns, garlic, ginger, red chilli, sesame oil, fenugreek, turmeric, salt",
        "shelf_life":  "3 months refrigerated.",
        "storage":     "Refrigerate immediately. Keep sealed at all times.",
        "variants": [
            {"id": "v-0006-200", "weight_grams": 200, "price": 220.00, "in_stock": True},
            {"id": "v-0006-400", "weight_grams": 400, "price": 420.00, "in_stock": False},
        ],
    },
]

# ── Seed function ──────────────────────────────────────────────────────────

async def seed() -> None:
    print("\n── Umadevi Pickles: Database Seeder ───────────────────────────\n")

    async with AsyncSessionLocal() as db:
        products_created  = 0
        products_updated  = 0
        variants_created  = 0

        for product_data in PRODUCTS:
            variants = product_data.pop("variants")

            # Upsert product — insert if not exists, update if exists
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
                variants_created += 1

        await db.commit()

    print(f"\n✅ Seeding complete")
    print(f"   Products created: {products_created}")
    print(f"   Products updated: {products_updated}")
    print(f"   Variants upserted: {variants_created}")
    print(f"\nNext step: python scripts/index_products.py")


if __name__ == "__main__":
    asyncio.run(seed())
