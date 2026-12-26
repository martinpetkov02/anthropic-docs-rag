"""Postgres connection helper.

Usage:
    from app.db import get_conn
    with get_conn() as conn:
        conn.execute(...)

We register the pgvector type adapter so psycopg can encode/decode `vector(...)`
columns as Python lists/numpy arrays automatically. Without this, you'd be
writing strings like "[0.1, 0.2, ...]" by hand.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator
from threading import Lock

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

_pool = None
_pool_lock = Lock()


def open_pool() -> None:
    global _pool
    from psycopg_pool import ConnectionPool
    from app.config import settings

    with _pool_lock:
        if _pool is not None:
            return
        def configure(conn):
            register_vector(conn)
            conn.commit()
        def reset(conn):
            conn.execute('SELECT pg_advisory_unlock_all()')
            conn.execute('RESET ALL')
            conn.execute('SET statement_timeout=30000')
            conn.commit()
        pool = ConnectionPool(os.environ['DATABASE_URL'],min_size=0,max_size=settings().pool_size,
                              timeout=5,kwargs={'connect_timeout':5,'options':'-c statement_timeout=30000'},
                              configure=configure,reset=reset,open=False)
        pool.open()
        _pool = pool


def close_pool() -> None:
    global _pool
    with _pool_lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.close(timeout=5)

@contextmanager
def get_conn(*, statement_timeout_ms: int | None = None) -> Iterator[psycopg.Connection]:
    """Yield a Postgres connection with pgvector types registered."""
    pool = _pool
    if pool is not None:
        with pool.connection() as conn:
            if statement_timeout_ms is not None:
                conn.execute(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}")
            yield conn
        return
    timeout = 30000 if statement_timeout_ms is None else int(statement_timeout_ms)
    with psycopg.connect(os.environ["DATABASE_URL"],connect_timeout=5,options=f'-c statement_timeout={timeout}') as conn:
        register_vector(conn)
        yield conn
