from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings
from app.retrieval.embedder import load_model
from app.routers import chat, feedback, admin, health

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)s}',
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info({"event": "startup", "env": settings.ENVIRONMENT})
    load_model()       # loads embedding model — blocks until ready
    logger.info({"event": "ready"})
    yield
    logger.info({"event": "shutdown"})

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="Umadevi Pickles RAG API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.ENVIRONMENT == "development" else None,
    redoc_url=None,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.FRONTEND_URL,
        "https://www.umadevipickles.in",
        "http://localhost:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type", "X-Admin-Key"],
)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(feedback.router)
app.include_router(admin.router)

@app.exception_handler(Exception)
async def global_handler(request: Request, exc: Exception):
    logger.error({"event": "unhandled_exception", "error": str(exc)})
    return JSONResponse(
        status_code=500,
        content={"error": "Something went wrong. Please try again."}
    )
