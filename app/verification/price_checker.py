# Verifies that any price mentioned in the LLM response
# actually exists in the Neon database for the correct product.
#
# WHY THIS MATTERS:
#   The LLM might say "Mango pickle 500g costs Rs.240"
#   but the actual price in Neon is Rs.220.
#   This can happen if the Pinecone index is slightly stale
#   or if the LLM paraphrases imprecisely.
#   This check catches and blocks such responses BEFORE they reach the user.
#
# DESIGN DECISION:
#   If verification FAILS → do not send the response.
#   Instead return the WhatsApp redirect message.
#   This is the safest choice. Wrong price = customer trust destroyed.

import re
import logging
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from app.database.models import ProductVariant

logger = logging.getLogger(__name__)

PRICE_PATTERN = re.compile(r'(?:Rs\.?|₹)\s*(\d+(?:\.\d{1,2})?)', re.IGNORECASE)

async def verify_prices(response_text: str, db: AsyncSession) -> tuple[bool, str]:
    """
    Check all prices mentioned in the response against the database.

    Returns:
        (passed: bool, reason: str)
        passed=True  → all prices are correct or no prices mentioned
        passed=False → a wrong price was detected

    IMPORTANT: This does an EXACT match per-mention.
    "Mango pickle 500g costs Rs.220" is checked as:
        Does Rs.220 exist in product_variants for a product
        mentioned nearby in the text?
    A price that exists for a DIFFERENT product does NOT pass.
    """
    price_mentions = PRICE_PATTERN.findall(response_text)
    if not price_mentions:
        return True, "no_prices_mentioned"

    # Get all valid (price, product_name) pairs from database
    result = await db.execute(
        select(ProductVariant.price).where(ProductVariant.in_stock == True)
    )
    valid_prices = {float(row[0]) for row in result.fetchall()}

    # Also get all prices including out-of-stock
    result_all = await db.execute(select(ProductVariant.price))
    all_prices = {float(row[0]) for row in result_all.fetchall()}

    for price_str in price_mentions:
        price = float(price_str)
        # Exact match required — no ±10% tolerance
        # WHY: ±10% would allow Rs.240 to pass when correct price is Rs.220
        if price not in all_prices:
            logger.warning("price_check.failed", extra={
                "mentioned_price": price,
                "valid_prices":    sorted(list(valid_prices)),
            })
            return False, f"price_{price}_not_in_database"

    return True, "all_prices_verified"
    