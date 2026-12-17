# Umadevi Pickles — RAG Customer Support API

An asynchronous **FastAPI** backend powering the customer support chatbot for **Umadevi Pickles** (`https://umadevipickles.in`). It uses **Retrieval-Augmented Generation (RAG)** — *a technique where a search system fetches verified facts from a knowledge base and feeds them to an AI model before it writes an answer* — to answer customer questions about pickles, sweets, snacks, prices, ingredients, and ordering.

When the system lacks confident context, detects unsafe input, or sees an upstream service outage, it falls back deterministically to a WhatsApp support redirect rather than guessing.

---

## Table of Contents

1. [How the Request Pipeline Works](#how-the-request-pipeline-works)
2. [Tech Stack](#tech-stack)
3. [Project Structure](#project-structure)
4. [Prerequisites & External Services](#prerequisites--external-services)
5. [Local Setup & Installation](#local-setup--installation)
6. [Database Seeding & Vector Indexing](#database-seeding--vector-indexing)
7. [Running the API Server](#running-the-api-server)
8. [API Reference](#api-reference)
9. [Running Tests](#running-tests)
10. [Configuration Reference](#configuration-reference)
11. [Deployment & Keep-Alive](#deployment--keep-alive)
12. [Known Limitations](#known-limitations)

---

## How the Request Pipeline Works

Every `POST /chat/message` request flows through a fixed sequence of checks and exits with one of five concrete `outcome` values (`answered`, `abstained`, `unavailable`, `blocked`, or `price_check_failed`):

```mermaid
flowchart TD
    Req["POST /chat/message<br/>(SlowAPI: 20 req/min per IP)"] --> Safety["1. Safety Filter<br/>Regex PII & injection check + Groq safety check"]
    Safety -- "BLOCKED or Groq error (fail-closed)" --> OutBlocked["Outcome: blocked"]
    Safety -- "SAFE" --> Intent["2. Query Understanding (Groq JSON mode)<br/>Extracts intent, category, diet_type, top_k"]

    Intent -- "GREETING / INTRO" --> Direct["Direct Greeting / Intro Reply<br/>(Skips Pinecone search)"]
    Direct -- "Success" --> OutAnswered["Outcome: answered<br/>(Saved to Redis + PostgreSQL)"]

    Intent -- "QUESTION (or fallback)" --> Embed["3. Cloud Embedding<br/>Pinecone Inference (llama-text-embed-v2)"]
    Embed --> Search["4. Vector Search (Pinecone)<br/>Metadata filters ($and) + score >= 0.35<br/>Relaxes filters once if empty"]
    Search -- "No matches >= 0.35" --> OutAbstained["Outcome: abstained<br/>(WhatsApp redirect)"]
    Search -- "Docs found" --> Gen["5. Answer Generation<br/>Groq (llama-3.1-8b-instant, temp=0.1)<br/>+ Redis 6-message history"]
    Gen -- "Groq failed / timed out" --> OutUnavailable["Outcome: unavailable<br/>(WhatsApp redirect)"]
    Gen -- "Reply generated" --> Price["6. Price Check<br/>Regex currency scan vs PostgreSQL variants"]
    Price -- "Price missing from DB" --> OutPriceFail["Outcome: price_check_failed<br/>(WhatsApp redirect)"]
    Price -- "Verified or no price mentioned" --> OutAnswered
```

### Core Design Choices
- **Fail-Closed Safety (`app/safety/filter.py`)**: Layer 1 checks input length (`<= 500` chars) and runs regular expressions (*pattern-matching rules*) for PII (*Personally Identifiable Information*, such as phone numbers, PAN, Aadhaar, card numbers, and emails) plus injection markers (`<script>`, `[INST]`, base64). Layer 2 asks Groq to classify intent as `SAFE` or `BLOCKED`. If Groq is unreachable, the filter fails closed (`BLOCKED`) so unchecked inputs do not pass through.
- **Single-Pass Query Understanding (`app/intent/intent_classifier.py`)**: One Groq call in JSON mode extracts `intent`, `category` (`pickle`, `sweet`, `snack`), `diet_type` (`veg`, `non_veg`), `product_name`, `query_type`, and `top_k` (clamped to `2–6`). Greetings bypass vector search to save latency and Pinecone read quota.
- **Adaptive Metadata Retrieval (`app/retrieval/pinecone_store.py`)**: Converts `QueryContext` into Pinecone metadata filters (`$and`, `$eq`, `$in`) and filters results below `PINECONE_MIN_SCORE` (`0.35`). If a filtered query returns nothing, it automatically retries once without filters before abstaining.
- **Stateless-Fallback Session Memory (`app/memory/session_store.py`)**: Stores the last `6` messages (`MAX_SESSION_MESSAGES`) in Upstash Redis over HTTP REST with a `1800s` (30-minute) **TTL** (*Time-To-Live — automatic expiration timer*). If Redis is unconfigured or unreachable, chat continues in stateless mode without crashing.
- **Incremental Vector Indexing (`scripts/index_products.py`)**: Uses **MD5** (*a fast content-fingerprinting hash*) stored in `data/.index_hashes.json` so re-runs embed and upsert only documents whose text actually changed.

---

## Tech Stack

| Layer | Technology | Purpose in This Repo |
| :--- | :--- | :--- |
| **Web Framework** | FastAPI (`>=0.138.1`), Uvicorn | Async REST API routing, Pydantic validation, CORS, and ASGI serving (`main.py`). |
| **Language** | Python `3.12` | Core runtime (`.python-version`, `pyproject.toml`). |
| **Relational DB** | PostgreSQL (Neon) + SQLAlchemy `2.0` + `asyncpg` | Async ORM storage for products, variants, interaction logs, and admin audit logs (`app/database/`). |
| **Vector DB & Embeddings** | Pinecone Serverless + Pinecone Inference (`llama-text-embed-v2`) | Cloud 768-dim embeddings (`input_type="query"` / `"passage"`) and cosine similarity search (`app/retrieval/`). |
| **LLM Inference** | Groq SDK (`llama-3.1-8b-instant`) | Safety classification, JSON query understanding, and grounded answer generation (`app/generation/`). |
| **Session Cache** | Upstash Redis (`upstash-redis`) | Async HTTP REST session storage (`app/memory/session_store.py`). |
| **Rate Limiting** | SlowAPI (`0.1.10`) | In-memory IP rate limit (`20/minute` on `POST /chat/message`). |
| **Testing** | `pytest`, `pytest-asyncio` | Unit tests and a 21-question integration script (`tests/`). |
| **Dependency Management** | `uv` (`pyproject.toml`, `uv.lock`, `requirements.txt`) | Deterministic package locking and environment setup. |

---

## Project Structure

```text
RAG_chatbot/
├── main.py                         # FastAPI app, CORS, SlowAPI limiter, global 500 handler
├── pyproject.toml                  # Project metadata and dependencies
├── requirements.txt                # Frozen pip requirements (generated via uv)
├── uv.lock                         # uv lockfile
├── .env.example                    # Environment variable template
├── .github/workflows/
│   └── keep_alive.yml              # GitHub Actions cron pinging /health/live every 14 mins
├── app/
│   ├── config.py                   # Pydantic Settings loader & validation
│   ├── database/
│   │   ├── base.py                 # SQLAlchemy DeclarativeBase
│   │   ├── models.py               # Product, ProductVariant, ChatInteraction, AuditLog
│   │   └── session.py              # Async engine, connection pool, get_db() dependency
│   ├── safety/filter.py            # Two-layer regex + LLM input filter
│   ├── intent/
│   │   ├── intent_classifier.py    # QueryContext parser & greeting/intro generator
│   │   └── intent_prompts.py       # Prompts for query understanding & greetings
│   ├── retrieval/
│   │   ├── embedder.py             # Pinecone Inference cloud embeddings
│   │   └── pinecone_store.py       # Metadata filter builder & Pinecone query client
│   ├── generation/
│   │   ├── groq_client.py          # AsyncGroq wrapper with timeout handling
│   │   └── prompts.py              # Grounded system prompt & context formatter
│   ├── verification/
│   │   └── price_checker.py        # Regex currency check against ProductVariant.price
│   ├── memory/
│   │   └── session_store.py        # Upstash Redis REST sliding-window history
│   ├── evaluation/
│   │   └── logger.py               # Writes ChatInteraction logs & feedback to PostgreSQL
│   └── routers/
│       ├── chat.py                 # POST /chat/message
│       ├── feedback.py             # POST /chat/feedback
│       ├── admin.py                # PUT stock/price & GET /admin/metrics
│       └── health.py               # GET /health & GET /health/live
├── data/
│   ├── products.json               # 20 seed products and variants
│   ├── faqs.json                   # 5 FAQ entries
│   ├── policies.json               # 3 store policy entries
│   ├── about.json                  # 3 brand heritage entries
│   └── .index_hashes.json          # MD5 hashes of indexed chunks (94 entries)
├── scripts/
│   ├── seed_products.py            # Creates tables & upserts products.json into PostgreSQL
│   ├── index_products.py           # Runs builders, diffs MD5 hashes, upserts to Pinecone
│   └── builders/                   # Auto-discovered document chunk builders (*_builder.py)
│       ├── __init__.py             # pkgutil auto-discovery registry
│       ├── base.py                 # BaseBuilder ABC & BuildContext dataclass
│       ├── product_builder.py      # Per-variant & per-product overview docs
│       ├── catalog_builder.py      # Full catalog, veg/non-veg guide, highlights
│       ├── faq_builder.py          # FAQ docs
│       ├── policy_builder.py       # Policy docs
│       └── about_builder.py        # Brand story docs
└── tests/
    ├── test_price_checker.py       # Unit tests for price_checker
    ├── test_retrieval.py           # Unit tests for Pinecone retrieval filtering
    ├── test_safety.py              # Unit tests for regex & LLM safety filter
    └── test_chat_questions.py      # 21-question end-to-end TestClient script
```

---

## Prerequisites & External Services

Before running the API locally, you will need:

1. **Python 3.12+** (see `.python-version`)
2. **Groq API Key** — LLM inference (`llama-3.1-8b-instant`)
3. **Pinecone API Key** — Vector index (`umadevi-pickles`) and cloud embeddings (`llama-text-embed-v2`)
4. **PostgreSQL Database** (e.g. Neon) — Connection string using the `postgresql+asyncpg://` driver
5. **Upstash Redis** *(optional)* — REST URL and token for multi-turn conversation memory (falls back to stateless mode if omitted)

---

## Local Setup & Installation

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd RAG_chatbot
```

### 2. Create a virtual environment and install dependencies

**Option A — Using `uv` (recommended, matches `uv.lock`):**
```bash
uv sync
```

**Option B — Using standard `venv` and `pip`:**
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and fill in your credentials:
```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Generate a strong `ADMIN_API_KEY`:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

> **Note:** On startup, `app/config.py` validates `.env` using Pydantic Settings (`case_sensitive=True`). If `GROQ_API_KEY`, `PINECONE_API_KEY`, `DATABASE_URL`, or `ADMIN_API_KEY` is missing, the application intentionally refuses to start.

---

## Database Seeding & Vector Indexing

Tables are created automatically when running the seeder (`scripts/seed_products.py` runs `Base.metadata.create_all` and uses PostgreSQL `ON CONFLICT DO UPDATE` upserts).

### 1. Seed PostgreSQL from `data/products.json`
```bash
python scripts/seed_products.py
```

### 2. Build and index chunks into Pinecone
```bash
python scripts/index_products.py
```
This script discovers all `*_builder.py` plugins in `scripts/builders/`, compares each chunk's MD5 hash against `data/.index_hashes.json`, and embeds/upserts only new or modified chunks.

To force a full re-index (ignoring stored hashes):
```bash
# Windows (PowerShell)
$env:FORCE_REINDEX="true"; python scripts/index_products.py

# macOS / Linux
FORCE_REINDEX=true python scripts/index_products.py
```

> **Important:** After updating product prices or stock via the Admin API, re-run `python scripts/index_products.py` so Pinecone's text chunks reflect the updated database state.

---

## Running the API Server

Start the development server with auto-reload:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- When `ENVIRONMENT=development` (default in `app/config.py`), interactive Swagger docs are available at `http://localhost:8000/docs`.
- When `ENVIRONMENT=production`, `/docs` and `/redoc` are disabled (`None`).

---

## API Reference

There are **7 endpoints** across 4 routers (`app/routers/`).

### 1. Chat & Feedback

| Method | Path | Rate Limit / Auth | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/chat/message` | `20/minute` per IP | Runs safety, query understanding, Pinecone retrieval, Groq generation, and price verification. |
| `POST` | `/chat/feedback` | Public | Records thumbs-up/down feedback (`positive` / `negative`) on a logged interaction. |

#### `POST /chat/message`
**Request:**
```json
{
  "message": "How much is mango pickle 500g?",
  "session_id": "optional-client-uuid"
}
```
**Response:**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "reply": "Our Andhra Mango Pickle (500g) is priced at Rs.220 and is currently in stock...",
  "outcome": "answered",
  "interaction_id": 42
}
```
Possible `outcome` values: `answered`, `abstained`, `unavailable`, `blocked`, `price_check_failed`.

#### `POST /chat/feedback`
**Request:**
```json
{
  "interaction_id": 42,
  "is_positive": true
}
```
**Response:** `{"status": "ok"}`

---

### 2. Admin Endpoints

All `/admin/*` endpoints require the `X-Admin-Key` header matching `ADMIN_API_KEY` (returns `403 Invalid admin key` otherwise).

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `PUT` | `/admin/products/{product_id}/variants/{weight_grams}/stock` | `X-Admin-Key` | Updates `in_stock` boolean and records an `AuditLog` entry atomically. |
| `PUT` | `/admin/products/{product_id}/variants/{weight_grams}/price` | `X-Admin-Key` | Updates variant `price` and records an `AuditLog` entry atomically. |
| `GET` | `/admin/metrics` | `X-Admin-Key` | Queries aggregated interaction counts, average latency, and feedback counts. |

**Example — Update Stock:**
```bash
curl -X PUT "http://localhost:8000/admin/products/prod-0001/variants/500/stock" \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: your_admin_key" \
  -d '{"in_stock": false}'
```

**Example — Update Price:**
```bash
curl -X PUT "http://localhost:8000/admin/products/prod-0001/variants/500/price" \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: your_admin_key" \
  -d '{"price": 230.0}'
```

---

### 3. Health Checks

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | Probes Pinecone index stats, Groq completion, Neon DB (`SELECT 1`), Redis (`PING`), and Pinecone Inference embedder; returns `healthy` or `degraded` with per-service latency (`ms`). |
| `GET` | `/health/live` | Public | Lightweight liveness check returning `{"status": "alive"}` for Render health checks. |

---

## Running Tests

### Unit Tests (`pytest`)
```bash
pytest -v
```

> **Current Test Suite Status (as of last audit: 10/12 passing):**
> - `tests/test_price_checker.py`: **3/3 passing** (uses mocked async DB sessions).
> - `tests/test_retrieval.py`: **3/4 passing** (`test_retrieve_filters_low_scores` asserts against a legacy `0.60` threshold while `app/config.py` uses `PINECONE_MIN_SCORE = 0.35`).
> - `tests/test_safety.py`: **4/5 passing** (`test_normal_question_passes` calls live Groq without mocking, so it fails closed when run offline or without a valid `GROQ_API_KEY`).

### End-to-End Question Harness
Runs 21 categorized test questions through FastAPI's `TestClient` (requires live API keys and seeded DB/Pinecone index):
```bash
python tests/test_chat_questions.py
```

---

## Configuration Reference

Settings are defined in `app/config.py` (`Settings` class):

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | Yes | — | Groq API key for LLM calls. |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Groq model identifier. |
| `GROQ_TIMEOUT_SECONDS` | No | `15` | Timeout in seconds for main answer generation. |
| `GROQ_MAX_TOKENS` | No | `350` | Maximum completion tokens for main replies. |
| `GROQ_TEMPERATURE` | No | `0.1` | Sampling temperature for grounded answers. |
| `PINECONE_API_KEY` | Yes | — | Pinecone API key (index queries & Inference API). |
| `PINECONE_INDEX_NAME` | No | `umadevi-pickles` | Target Pinecone serverless index. |
| `PINECONE_TOP_K` | No | `3` | Default document count if not overridden by query understanding (`2–6`). |
| `PINECONE_EMBED_MODEL` | No | `llama-text-embed-v2` | Cloud embedding model (768 dimensions). |
| `PINECONE_MIN_SCORE` | No | `0.35` | Minimum cosine similarity score to accept retrieved chunks. |
| `DATABASE_URL` | Yes | — | Async PostgreSQL URI (`postgresql+asyncpg://...`). |
| `UPSTASH_REDIS_REST_URL` | No | `""` | Upstash Redis REST endpoint. |
| `UPSTASH_REDIS_REST_TOKEN` | No | `""` | Upstash Redis REST token. |
| `SESSION_TTL_SECONDS` | No | `1800` | Redis conversation history expiry (30 minutes). |
| `MAX_SESSION_MESSAGES` | No | `6` | Sliding window size (last 3 user + 3 assistant messages). |
| `ADMIN_API_KEY` | Yes | — | Secret key expected in `X-Admin-Key` header. |
| `FRONTEND_URL` | No | `https://umadevipickles.in` | Primary CORS origin. |
| `ENVIRONMENT` | No | `development` | `development` (enables `/docs` and SQL echo) or `production`. |
| `WHATSAPP_NUMBER` | No | `+91XXXXXXXXXX` | Fallback contact number shown on abstain/outage responses. |
| `LANGCHAIN_API_KEY` | No | `""` | Optional tracing env var (configured in settings; SDK not directly called in code). |
| `LANGCHAIN_TRACING_V2` | No | `"false"` | Optional tracing flag. |
| `LANGCHAIN_PROJECT` | No | `rag-chatbot` | Optional tracing project name. |

---

## Deployment & Keep-Alive

- **Hosting**: Configured for Render's native Python runtime (`uvicorn main:app --host 0.0.0.0 --port $PORT`). No `Dockerfile` is included in the repository.
- **CORS (`main.py`)**: Allows `FRONTEND_URL`, `https://www.umadevipickles.in`, and `http://localhost:3000` for `GET`, `POST`, and `PUT` requests with `Content-Type` and `X-Admin-Key` headers.
- **Keep-Alive Workflow (`.github/workflows/keep_alive.yml`)**: A GitHub Actions cron job runs every 14 minutes (`*/14 * * * *`) to `curl` the `/health/live` endpoint so free-tier Render instances do not spin down from inactivity.

---

## Known Limitations

1. **Catalog-Wide Price Check (`app/verification/price_checker.py`)**: `verify_prices()` checks whether any currency figure mentioned in the LLM reply exists anywhere in `product_variants.price` (including out-of-stock variants). It does not yet bind a quoted price to the specific product or weight being discussed, nor reject out-of-stock variant prices.
2. **Broken Interval Syntax in `/admin/metrics` (`app/routers/admin.py`)**: The SQL query in `metrics()` uses `interval '{days} days'` inside a non-formatted `text(...)` string rather than parameterized SQL (e.g., `make_interval(days => :days)`), which raises a PostgreSQL interval parsing error at runtime.
3. **No Alembic Migration Scripts**: `alembic` is listed in `pyproject.toml`, but no `alembic.ini` or migration history exists; schema tables are created via `Base.metadata.create_all` in `scripts/seed_products.py`.
4. **In-Memory Rate Limiting**: `slowapi` stores rate-limit counters in local process memory, so limits apply per worker process rather than globally across multiple instances.
