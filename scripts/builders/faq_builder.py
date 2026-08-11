# Builds FAQ documents from data/faqs.json.

import json
import os
from scripts.builders.base import BaseBuilder, BuildContext


class FaqBuilder(BaseBuilder):
    """Generates one document per FAQ entry."""

    name = "faqs"

    async def build(self, context: BuildContext) -> list[dict]:
        faq_file = os.path.join(context.data_dir, "faqs.json")
        if not os.path.exists(faq_file):
            print(f"  {faq_file} not found — skipping FAQs")
            return []

        with open(faq_file) as f:
            faqs = json.load(f)

        return [
            {
                "id":       f"faq_{i}",
                "text":     f"Question: {faq['question']}\nAnswer: {faq['answer']}",
                "metadata": {"type": "faq"},
            }
            for i, faq in enumerate(faqs)
        ]
