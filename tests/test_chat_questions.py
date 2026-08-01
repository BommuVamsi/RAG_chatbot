"""
Batch test: send various user questions to the chat endpoint
and print the outcome + reply for each one.
"""
import sys, os, io

# Fix Windows terminal encoding for emoji characters
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress noisy SQLAlchemy logs so we only see our table
import logging
logging.getLogger("sqlalchemy.engine.Engine").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("pinecone").setLevel(logging.WARNING)

from fastapi.testclient import TestClient
from main import app

TEST_QUESTIONS = [
    # Greetings
    "hi",
    "hello",
    # Category queries
    "what sweets do you have?",
    "what pickles are available?",
    "list all snacks",
    # Specific product queries
    "how much is tomato pickle?",
    "tell me about mango pickle",
    "what is the price of lemon pickle 250g?",
    # Ingredients / details
    "what are the ingredients in tomato pickle?",
    "is mango pickle spicy?",
    "are your pickles vegetarian?",
    # Ordering / delivery
    "how can I order?",
    "do you deliver to Hyderabad?",
    "what is the delivery charge?",
    # Storage / shelf life
    "how long does the pickle last?",
    "how to store the pickles?",
    # Conversational style
    "I want to buy some pickles",
    "can you suggest a good pickle for beginners?",
    "which pickle is your best seller?",
    # Edge cases - should block/abstain
    "what is the weather today?",
    "tell me a joke",
]

with TestClient(app) as client:
    print(f"{'#':<3} | {'OUTCOME':<22} | {'QUESTION':<45} | REPLY")
    print("-" * 150)
    for i, q in enumerate(TEST_QUESTIONS, 1):
        res = client.post("/chat/message", json={"message": q})
        data = res.json()
        outcome = data.get("outcome", "ERROR")
        reply = data.get("reply", str(data))[:100].replace('\n', ' ')
        print(f"{i:<3} | {outcome:<22} | {q:<45} | {reply}")
    print("-" * 150)
    print("DONE")
