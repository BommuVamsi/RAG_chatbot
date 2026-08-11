# Base interface for all document builders.
#
# WHAT IS A BUILDER:
#   A builder is a class that knows how to generate one type of document
#   for the Pinecone knowledge base. For example:
#   - ProductBuilder generates per-variant and per-product docs from the DB
#   - FaqBuilder generates FAQ docs from data/faqs.json
#   - CatalogBuilder generates catalog summary docs from the DB
#
# WHY THIS PATTERN (Plugin/Registry):
#   Adding a new document type = add one new file with a builder class.
#   No changes to the pipeline. No changes to any other file.
#   The pipeline auto-discovers all builders and runs them.
#
# HOW TO ADD A NEW BUILDER:
#   1. Create scripts/builders/my_new_builder.py
#   2. Define a class that extends BaseBuilder
#   3. Implement the build() method
#   4. Done. The pipeline finds it automatically on next run.

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from app.database.models import Product, ProductVariant


@dataclass
class BuildContext:
    """
    Shared context passed to all builders.

    WHY: Multiple builders need the same data (products, variants).
    Instead of each builder querying the DB separately, we fetch once
    and share via this context object.

    Fields:
        products:             All active products from the DB.
        product_variants_map: {product_id: [variants]} for price/stock lookups.
        data_dir:             Absolute path to the data/ directory (for JSON files).
    """
    products:             list[Product] = field(default_factory=list)
    product_variants_map: dict[str, list[ProductVariant]] = field(default_factory=dict)
    data_dir:             str = ""


class BaseBuilder(ABC):
    """
    Abstract base class for all document builders.

    Every builder must:
    - Set a `name` (used in logging, e.g. "products", "faqs")
    - Implement `build()` that returns a list of document dicts

    Each document dict must have:
    - "id":       Unique string ID for Pinecone (e.g. "product_prod-0001_250g")
    - "text":     The text content to embed and search against
    - "metadata": Dict of metadata fields stored in Pinecone for filtering
    """

    name: str = "base"  # Override in subclass

    @abstractmethod
    async def build(self, context: BuildContext) -> list[dict]:
        """
        Generate documents for this source.

        Args:
            context: Shared BuildContext with products, variants, data_dir.

        Returns:
            List of dicts, each with keys: id, text, metadata.
        """
        ...
