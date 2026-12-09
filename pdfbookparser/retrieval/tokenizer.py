"""Deterministic tokenization for SQLite FTS5."""

from __future__ import annotations

import re
from typing import Iterable, List

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[\u3400-\u9fff]+"
)


def tokenize(text: str) -> List[str]:
    """Tokenize Chinese with character bigrams and keep English/number words."""
    tokens: List[str] = []
    for match in _TOKEN_RE.finditer(text or ""):
        value = match.group(0)
        if re.fullmatch(r"[\u3400-\u9fff]+", value):
            if len(value) == 1:
                tokens.append(value)
            else:
                tokens.extend(
                    value[index : index + 2]
                    for index in range(len(value) - 1)
                )
            continue

        lowered = value.lower()
        tokens.append(lowered)
        if "-" in lowered or "_" in lowered:
            tokens.extend(
                part
                for part in re.split(r"[-_]+", lowered)
                if part
            )
    return tokens


def tokenized_text(text: str) -> str:
    """Return the space-separated token stream indexed by FTS5."""
    return " ".join(tokenize(text))


def fts_query(query: str) -> str:
    """Build a safe OR query from already pre-tokenized terms."""
    return fts_query_tokens(tokenize(query))


def fts_query_tokens(tokens: Iterable[str]) -> str:
    """Build a safe OR expression from an explicit token list."""
    expressions: List[str] = []
    seen = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        escaped = token.replace('"', '""')
        expressions.append('"%s"' % escaped)
    return " OR ".join(expressions)


def unique_query_terms(query: str, limit: int = 30) -> List[str]:
    """Return unique query tokens for response metadata."""
    result: List[str] = []
    for token in tokenize(query):
        if token not in result:
            result.append(token)
        if len(result) >= limit:
            break
    return result
