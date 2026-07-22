# Admin endpoints for managing products.
# All changes go to Neon DB. Re-indexing Pinecone is a SEPARATE step.
# WHY SEPARATE: Pinecone indexing takes time and should not block HTTP requests.

from fastapi import APIRouter, Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from app.config import settings
from app.database.session import get_db
from app.database.models import Product, ProductVariant, AuditLog

router = APIRouter()
api_key_header = APIKeyHeader(name="X-Admin-Key")


def require_admin(key: str = Security(api_key_header)):
    if key != settings.ADMIN_API_KEY:
        raise HTTPException(403, "Invalid admin key")


class StockUpdate(BaseModel):
    in_stock: bool


class PriceUpdate(BaseModel):
    price: float


class MetricsQuery(BaseModel):
    days: int = 7   # default 7, override by passing ?days=30


@router.put("/admin/products/{product_id}/variants/{weight_grams}/stock")
async def update_stock(
    product_id:   str,
    weight_grams: int,
    body:         StockUpdate,
    db:           AsyncSession = Depends(get_db),
    _:            str          = Depends(require_admin),
):
    """Update stock status for one variant."""
    result = await db.execute(
        select(ProductVariant).where(
            ProductVariant.product_id   == product_id,
            ProductVariant.weight_grams == weight_grams,
        )
    )
    variant = result.scalar_one_or_none()
    if not variant:
        raise HTTPException(404, "Variant not found")

    old_stock    = variant.in_stock
    variant.in_stock = body.in_stock

    db.add(AuditLog(
        action="variant.stock_updated",
        entity_type="product_variant",
        entity_id=f"{product_id}_{weight_grams}g",
        payload={
            "product_id":   product_id,
            "weight_grams": weight_grams,
            "old_in_stock": old_stock,
            "new_in_stock": body.in_stock,
        },
    ))
    await db.commit()

    return {
        "message": "Stock updated. Re-run the Pinecone indexer to reflect in chatbot.",
        "product_id":   product_id,
        "weight_grams": weight_grams,
        "in_stock":     body.in_stock,
    }


@router.put("/admin/products/{product_id}/variants/{weight_grams}/price")
async def update_price(
    product_id:   str,
    weight_grams: int,
    body:         PriceUpdate,
    db:           AsyncSession = Depends(get_db),
    _:            str          = Depends(require_admin),
):
    """Update price for one variant."""
    result = await db.execute(
        select(ProductVariant).where(
            ProductVariant.product_id   == product_id,
            ProductVariant.weight_grams == weight_grams,
        )
    )
    variant = result.scalar_one_or_none()
    if not variant:
        raise HTTPException(404, "Variant not found")

    old_price    = float(variant.price)
    variant.price = body.price

    db.add(AuditLog(
        action="variant.price_updated",
        entity_type="product_variant",
        entity_id=f"{product_id}_{weight_grams}g",
        payload={
            "product_id":product_id,
            "old_price": old_price,
            "new_price": body.price,
        },
    ))
    await db.commit()

    return {
        "message": "Price updated. Re-run the Pinecone indexer to reflect in chatbot.",
        "product_id":   product_id,
        "weight_grams": weight_grams,
        "new_price":    body.price,
    }


@router.get("/admin/metrics")
async def metrics(days: int = 7, db: AsyncSession = Depends(get_db), _: str = Depends(require_admin)):
    """Weekly performance review. Run this to understand chatbot quality."""
    from sqlalchemy import func, text
    result = await db.execute(text("""
        SELECT
            outcome,
            COUNT(*)                                    AS total,
            ROUND(AVG(latency_ms))                      AS avg_latency_ms,
            COUNT(CASE WHEN feedback='positive' THEN 1 END) AS thumbs_up,
            COUNT(CASE WHEN feedback='negative' THEN 1 END) AS thumbs_down
        FROM chat_interactions
        WHERE created_at > now() - interval '{days} days'
        GROUP BY outcome
        ORDER BY total DESC
    """))
    rows = result.fetchall()
    return {"weekly_metrics": [dict(row._mapping) for row in rows]}
