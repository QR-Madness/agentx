"""Database connection management for PostgreSQL and Redis."""

import atexit
import logging
import threading
from contextlib import contextmanager
from typing import ClassVar
from collections.abc import Generator
import redis
from sqlalchemy import create_engine, Engine, text
from sqlalchemy.orm import sessionmaker, Session as SQLSession

from .config import get_settings

logger = logging.getLogger(__name__)

# Thread locks for singleton initialization (reentrant to avoid deadlocks)
_postgres_lock = threading.RLock()
_redis_lock = threading.RLock()


# PostgreSQL Connection Manager (lazy initialization)
class PostgresConnection:
    """PostgreSQL connection manager with lazy initialization."""

    _engine: ClassVar[Engine | None] = None
    _session_factory: ClassVar[sessionmaker[SQLSession] | None] = None

    @classmethod
    def get_engine(cls) -> Engine:
        """Get or create SQLAlchemy engine (thread-safe)."""
        if cls._engine is None:
            with _postgres_lock:
                # Double-check pattern
                if cls._engine is None:
                    settings = get_settings()
                    cls._engine = create_engine(
                        settings.postgres_uri,
                        pool_size=settings.postgres_pool_size,
                        max_overflow=settings.postgres_pool_max_overflow,
                        connect_args={"connect_timeout": settings.connection_timeout}
                    )
        return cls._engine  # type: ignore[return-value]

    @classmethod
    def get_session_factory(cls) -> sessionmaker[SQLSession]:
        """Get or create session factory (thread-safe)."""
        if cls._session_factory is None:
            with _postgres_lock:
                if cls._session_factory is None:
                    cls._session_factory = sessionmaker(
                        bind=cls.get_engine(),
                        autocommit=False,
                        autoflush=False
                    )
        return cls._session_factory  # type: ignore[return-value]

    @classmethod
    def health_check(cls) -> dict:
        """Probe PostgreSQL connectivity. Returns {"status", "error"}."""
        try:
            with get_postgres_session() as session:
                session.execute(text("SELECT 1"))
            return {"status": "healthy", "error": None}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    @classmethod
    def close(cls) -> None:
        """Close the engine and dispose connections."""
        with _postgres_lock:
            if cls._engine:
                cls._engine.dispose()
                cls._engine = None
                cls._session_factory = None


@contextmanager
def get_postgres_session() -> Generator[SQLSession]:
    """Context manager for PostgreSQL sessions."""
    session = PostgresConnection.get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# Redis Connection Manager
class RedisConnection:
    """Redis in-memory data store connection manager."""

    _client: ClassVar[redis.Redis | None] = None

    @classmethod
    def get_client(cls) -> redis.Redis:
        """Get or create Redis client instance (thread-safe)."""
        if cls._client is None:
            with _redis_lock:
                # Double-check pattern
                if cls._client is None:
                    settings = get_settings()
                    cls._client = redis.from_url(
                        settings.redis_uri,
                        decode_responses=True,
                        socket_timeout=settings.connection_timeout,
                        socket_connect_timeout=settings.connection_timeout,
                        # redis-py 8 speaks RESP3 but keeps the RESP2 reply shapes
                        # unless told otherwise. The stream readers
                        # (background/chat_jobs, streaming/chat_run) parse those
                        # shapes, so pin them rather than inherit a default.
                        legacy_responses=True,
                    )
        return cls._client  # type: ignore[return-value]

    @classmethod
    def health_check(cls) -> dict:
        """Probe Redis connectivity. Returns {"status", "error"}."""
        try:
            cls.get_client().ping()
            return {"status": "healthy", "error": None}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    @classmethod
    def close(cls) -> None:
        """Close the Redis client connection."""
        with _redis_lock:
            if cls._client:
                cls._client.close()
                cls._client = None


def close_all_connections():
    """Close all database connections with timeout. Called on process shutdown."""
    import queue
    
    results = queue.Queue()
    
    def _close_postgres():
        try:
            PostgresConnection.close()
            results.put("postgres")
        except Exception as e:
            logger.warning(f"Failed to close PostgreSQL connection on shutdown: {e}", exc_info=True)

    def _close_redis():
        try:
            RedisConnection.close()
            results.put("redis")
        except Exception as e:
            logger.warning(f"Failed to close Redis connection on shutdown: {e}", exc_info=True)
    
    # Close connections in parallel with daemon threads
    threads = []
    for close_fn in [_close_postgres, _close_redis]:
        t = threading.Thread(target=close_fn, daemon=True)
        t.start()
        threads.append(t)
    
    # Wait briefly for cleanup (2 seconds max)
    for t in threads:
        t.join(timeout=2)


def get_redis_client() -> redis.Redis | None:
    """
    Get Redis client instance, returning None if connection fails.

    This is a convenience function for cases where Redis is optional
    (e.g., caching) and failure should not raise an exception.

    Returns:
        Redis client or None if unavailable
    """
    try:
        client = RedisConnection.get_client()
        # Test connection with a ping
        client.ping()
        return client
    except Exception as e:
        logger.debug(f"Redis unavailable, returning None: {e}")
        return None


# Register cleanup function to run on process exit
atexit.register(close_all_connections)
