"""Durable LangGraph checkpoint configuration (SQLite or Memory)."""

from __future__ import annotations

import pathlib
import sqlite3
import threading
from typing import Tuple

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from resolvos_engine.config import EngineSettings


def build_checkpointer(settings: EngineSettings) -> Tuple[BaseCheckpointSaver, sqlite3.Connection | None]:
    """Create a durable LangGraph checkpointer isolated from Spring financial tables."""
    if settings.checkpoint_backend == "memory":
        return MemorySaver(), None

    db_path = pathlib.Path(settings.checkpoint_sqlite_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    # FULL: with NORMAL a power loss can drop the latest commits, such as a case paused for review.
    conn.execute("PRAGMA synchronous=FULL;")

    # Guard sqlite connection with a lock inside SqliteSaver
    saver = SqliteSaver(conn)
    if not hasattr(saver, "lock"):
        saver.lock = threading.Lock()
    saver.setup()
    return saver, conn
