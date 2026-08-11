# Builds policy documents from data/policies.json.

import json
import os
from scripts.builders.base import BaseBuilder, BuildContext


class PolicyBuilder(BaseBuilder):
    """Generates one document per policy entry."""

    name = "policies"

    async def build(self, context: BuildContext) -> list[dict]:
        policy_file = os.path.join(context.data_dir, "policies.json")
        if not os.path.exists(policy_file):
            print(f"  {policy_file} not found — skipping policies")
            return []

        with open(policy_file) as f:
            policies = json.load(f)

        return [
            {
                "id":       f"policy_{i}",
                "text":     f"Topic: {policy['topic']}\n{policy['content']}",
                "metadata": {"type": "policy", "topic": policy.get("topic", "")},
            }
            for i, policy in enumerate(policies)
        ]
