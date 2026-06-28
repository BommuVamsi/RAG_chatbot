# Async SQLAlchemy engine using asyncpg driver.
# WHY ASYNC: FastAPI is async. Using sync SQLAlchemy in an async app
# blocks the event loop and kills concurrency under load.

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from app.config import settings

engine = create_async_engine(
    settings.DATABASE_URL,
    pool_size=5,            # No. of connections to keep open
    max_overflow=2,         # extra connections when needed
    pool_timeout=30,        # how long to wait for a connection
    pool_pre_ping=True,     # Check connection is alive before using it
    echo=settings.ENVIRONMENT == "development",  # Log SQL queries in development mode
)

AsyncSessionLocal = async_sessionmaker(
    engine,                 # Async engine
    class_=AsyncSession,    # Use async session class
    expire_on_commit=False  # Don't auto-refresh sessions after commit
)

async def get_db():
    """FastAPI dependency. Yields one database session per request."""
    async with AsyncSessionLocal() as session:  # Create an async session
        try:
            yield session             # Yield the session for use in routes
            await session.commit()    # Commit changes after successful operation
        except Exception:             # On error
            await session.rollback()  # Rollback on error
            raise                   # Re-raise the exception
        finally:
            await session.close()       # Always close session when done with request
