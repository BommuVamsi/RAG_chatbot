# Builds catalog summary documents (full catalog, veg/non-veg guide, bestsellers).
#
# WHY catalog docs:
#   Individual product docs don't help with broad questions like
#   "what do you sell?" or "are pickles vegetarian?"
#   These summary docs give the LLM a bird's-eye view of the product range.

from scripts.builders.base import BaseBuilder, BuildContext


class CatalogBuilder(BaseBuilder):
    """Generates catalog summary docs from the product list."""

    name = "catalog"

    async def build(self, context: BuildContext) -> list[dict]:
        products = context.products
        if not products:
            return []

        docs = []

        # Group products by category
        categories = {}
        for p in products:
            cat = (p.category or "other").lower()
            categories.setdefault(cat, []).append(p)

        # Doc 1: Full product catalog
        docs.append(self._build_full_catalog(categories, context.product_variants_map))

        # Doc 2: Veg vs Non-Veg classification
        docs.append(self._build_veg_nonveg_guide(products))

        # Doc 3: Bestsellers and featured products
        docs.append(self._build_highlights(products))

        return docs

    def _build_full_catalog(self, categories, product_variants_map) -> dict:
        catalog_lines = ["Complete Product Catalog — Umadevi Pickles\n"]
        for cat, cat_products in sorted(categories.items()):
            cat_label = cat.capitalize() + "s"
            catalog_lines.append(f"\n{cat_label}:")
            for p in sorted(cat_products, key=lambda x: x.name):
                veg_tag = "Veg" if p.is_veg else "Non-Veg"
                variants = product_variants_map.get(p.id, [])
                price_range = ""
                if variants:
                    prices = [float(v.price) for v in variants]
                    price_range = f" — Rs.{min(prices):.0f} to Rs.{max(prices):.0f}"
                catalog_lines.append(f"- {p.name} ({veg_tag}){price_range}")

        return {
            "id":       "catalog_full",
            "text":     "\n".join(catalog_lines),
            "metadata": {"type": "catalog", "topic": "full_product_catalog"},
        }

    def _build_veg_nonveg_guide(self, products) -> dict:
        veg = [p for p in products if p.is_veg]
        nonveg = [p for p in products if not p.is_veg]

        lines = ["Vegetarian and Non-Vegetarian Product Guide — Umadevi Pickles\n"]
        lines.append(f"Vegetarian Products ({len(veg)} items):")
        for p in sorted(veg, key=lambda x: x.name):
            lines.append(f"- {p.name} (Category: {p.category})")
        lines.append(f"\nNon-Vegetarian Products ({len(nonveg)} items):")
        for p in sorted(nonveg, key=lambda x: x.name):
            lines.append(f"- {p.name} (Category: {p.category})")
        lines.append("\nAll products are clearly marked as Vegetarian or Non-Vegetarian.")

        return {
            "id":       "catalog_veg_nonveg",
            "text":     "\n".join(lines),
            "metadata": {"type": "catalog", "topic": "veg_nonveg_guide"},
        }

    def _build_highlights(self, products) -> dict:
        bestsellers = [p for p in products if p.is_bestseller]
        featured = [p for p in products if p.is_featured]
        new_products = [p for p in products if p.is_new]

        lines = ["Popular and Featured Products — Umadevi Pickles\n"]
        if bestsellers:
            lines.append("Our Bestsellers:")
            for p in sorted(bestsellers, key=lambda x: x.name):
                veg_tag = "Veg" if p.is_veg else "Non-Veg"
                lines.append(f"- {p.name} ({veg_tag}) — {p.tagline or ''}")
        if featured:
            lines.append("\nFeatured Products:")
            for p in sorted(featured, key=lambda x: x.name):
                veg_tag = "Veg" if p.is_veg else "Non-Veg"
                lines.append(f"- {p.name} ({veg_tag}) — {p.tagline or ''}")
        if new_products:
            lines.append("\nNew Arrivals:")
            for p in sorted(new_products, key=lambda x: x.name):
                veg_tag = "Veg" if p.is_veg else "Non-Veg"
                lines.append(f"- {p.name} ({veg_tag}) — {p.tagline or ''}")

        return {
            "id":       "catalog_highlights",
            "text":     "\n".join(lines),
            "metadata": {"type": "catalog", "topic": "bestsellers_featured"},
        }
