"""SQLite single-writer service — generic per-DB write-contention pattern."""

from .writer_client import (
    InnerMemoryWriterClient,
    WriteResult,
    WriterDisabledError,
    WriterError,
    get_client,
    reset_client,
)

SqliteWriterClient = InnerMemoryWriterClient

__all__ = [
    # Generic names (preferred)
    "SqliteWriterClient",
    # Backwards-compat names
    "InnerMemoryWriterClient",
    "WriteResult",
    "WriterDisabledError",
    "WriterError",
    "get_client",
    "reset_client",
]
