# Central configuration using Pydantic Settings.
# If any required variable is missing, the app refuses to start
# with a clear error message. This is intentional.

from pydantic_settings import BaseSettings
from typing import Literal

class Settings(BaseSettings):
    # LLM
    GROQ_API_KEY: str
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    GROQ_TIMEOUT_SECONDS: int = 15
    GROQ_MAX_TOKENS: int = 350
    GROQ_TEMPERATURE: float = 0.1
    # WHY temperature 0.1: Low temperature = more deterministic answers.
    # For factual questions about prices and stock, we want consistency
    # not creativity. 0 would be fully deterministic but sometimes
    # produces stilted text. 0.1 is the production sweet spot.

    # Vector DB
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str = "umadevi-pickles"
    PINECONE_TOP_K: int = 3
    # WHY 0.50 threshold: Balanced threshold for nomic-embed-text-v1.
    # Intent-based queries ("I want to buy", "suggest a pickle") score 0.45-0.58.
    # Below 0.50 the retrieved document is genuinely irrelevant.
    PINECONE_MIN_SCORE: float = 0.50

    # Database
    DATABASE_URL: str

    # Redis
    UPSTASH_REDIS_REST_URL: str = ""
    UPSTASH_REDIS_REST_TOKEN: str = ""
    SESSION_TTL_SECONDS: int = 1800       # 30 minutes
    MAX_SESSION_MESSAGES: int = 6         # last 3 user + 3 assistant turns

    # Monitoring
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_TRACING_V2: str = "false"
    LANGCHAIN_PROJECT: str = "rag-chatbot"

    # Security
    ADMIN_API_KEY: str

    # App
    FRONTEND_URL: str = "https://umadevipickles.in"
    ENVIRONMENT: Literal["development", "production"] = "development"
    WHATSAPP_NUMBER: str = "+91XXXXXXXXXX"

    # Embeddings
    EMBEDDING_MODEL: str = "nomic-ai/nomic-embed-text-v1"
    EMBEDDING_DIMENSION: int = 768

    model_config = {"env_file": ".env", "case_sensitive": True}

settings = Settings()
