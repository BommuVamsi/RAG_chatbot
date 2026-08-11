# Builds per-variant and per-product overview documents.
#
# WHY per-variant docs:
#   If a user asks "is mango pickle 500g in stock?", we want to retrieve
#   the specific 500g document, not the full product overview.
#   Granular chunks = more precise retrieval.
#
# WHY per-product overview docs:
#   Some questions ("what sizes does mango pickle come in?") need
#   a view across all variants, not just one.

from scripts.builders.base import BaseBuilder, BuildContext


class ProductBuilder(BaseBuilder):
    """Generates one doc per variant + one overview per product."""

    name = "products"

    async def build(self, context: BuildContext) -> list[dict]:
        docs = []

        for product in context.products:
            variants = context.product_variants_map.get(product.id, [])
            if not variants:
                continue

            # One doc per variant (each weight/price combo)
            for variant in variants:
                docs.append(self._build_variant_doc(product, variant))

            # One overview doc per product (all variants summarised)
            docs.append(self._build_overview_doc(product, variants))

        return docs

    def _build_variant_doc(self, product, variant) -> dict:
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

    def _build_overview_doc(self, product, variants) -> dict:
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
