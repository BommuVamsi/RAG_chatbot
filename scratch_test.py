"""
End-to-end verification of the Query Understanding + Smart Retrieval pipeline.
Tests all 5 queries from the implementation plan.
"""
import requests
import json
import sys

BASE_URL = "http://127.0.0.1:8000"

TESTS = [
    # (query, expected_outcome, description)
    ("what products do you sell?", "answered", "Broad catalog query -> should hit catalog_full doc"),
    ("are pickles vegetarian?", "answered", "Diet query -> should hit veg_nonveg guide"),
    ("do you have non-veg options?", "answered", "Non-veg filter -> should filter to non-veg products"),
    ("what sweets do you have?", "answered", "Category filter -> should filter to category=sweet"),
    ("how much is mango pickle?", "answered", "Specific product -> should retrieve mango pickle variants"),
    ("hi", "answered", "Greeting -> should generate warm response, no retrieval"),
    ("who are you?", "answered", "Intro -> should explain bot identity"),
]

def run_tests():
    print("=" * 70)
    print("RAG Pipeline E2E Verification")
    print("=" * 70)

    passed = 0
    failed = 0

    for query, expected_outcome, description in TESTS:
        print(f"\n{'-' * 70}")
        print(f"QUERY: \"{query}\"")
        print(f"EXPECT: {expected_outcome} | {description}")

        try:
            r = requests.post(
                f"{BASE_URL}/chat/message",
                json={"message": query},
                timeout=30,
            )
            d = r.json()
            outcome = d.get("outcome", "unknown")
            reply = d.get("reply", "")

            status = "[PASS]" if outcome == expected_outcome else "[FAIL]"
            if outcome == expected_outcome:
                passed += 1
            else:
                failed += 1

            print(f"RESULT: {status} (outcome={outcome})")
            print(f"REPLY:  {reply[:250]}{'...' if len(reply) > 250 else ''}")

        except Exception as e:
            failed += 1
            print(f"RESULT: [ERROR]: {e}")

    print(f"\n{'=' * 70}")
    print(f"SUMMARY: {passed} passed, {failed} failed, {len(TESTS)} total")
    print("=" * 70)

    sys.exit(0 if failed == 0 else 1)

if __name__ == "__main__":
    run_tests()
