"""Structure-aware retrieval for parsed PDF books."""

from .indexer import index_document
from .agent import RetrievalAgent, ask, verify_citation
from .backend import (
    QueryInput,
    RetrievalBackend,
    SqliteBackend,
    create_backend,
    select_backend,
)
from .search import SearchOptions, get_toc, list_books, read_section, search
from .router import RouteResult, route
from .store import connect_database, initialize_database

__all__ = [
    "connect_database",
    "RetrievalBackend",
    "QueryInput",
    "RetrievalAgent",
    "RouteResult",
    "SearchOptions",
    "SqliteBackend",
    "create_backend",
    "select_backend",
    "get_toc",
    "index_document",
    "initialize_database",
    "list_books",
    "read_section",
    "route",
    "search",
    "ask",
    "verify_citation",
]
