from collections.abc import Iterator

import pytest

from src.ingestion.chunking import get_code_chunker, get_text_chunker


@pytest.fixture(autouse=True)
def clear_chunker_caches() -> Iterator[None]:
    """Clear cached chunkers before and after each ingestion test."""
    get_text_chunker.cache_clear()
    get_code_chunker.cache_clear()
    yield
    get_text_chunker.cache_clear()
    get_code_chunker.cache_clear()
