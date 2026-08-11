# Builds brand story / about documents from data/about.json.

import json
import os
from scripts.builders.base import BaseBuilder, BuildContext


class AboutBuilder(BaseBuilder):
    """Generates one document per about/brand story entry."""

    name = "about"

    async def build(self, context: BuildContext) -> list[dict]:
        about_file = os.path.join(context.data_dir, "about.json")
        if not os.path.exists(about_file):
            print(f"  {about_file} not found — skipping about section")
            return []

        with open(about_file) as f:
            items = json.load(f)

        return [
            {
                "id":       f"about_{i}",
                "text":     f"Topic: {item['topic']}\n{item['content']}",
                "metadata": {"type": "about", "topic": item.get("topic", "")},
            }
            for i, item in enumerate(items)
        ]
