"""Content: the grounded bilingual Daily Fact (Gemini), its settings and its fact store.

The Daily Fact flow and CLI live in vienna_daily.content.daily_fact. It is not imported here,
so `python -m vienna_daily.content.daily_fact` does not load the module twice.
"""

from vienna_daily.content.gemini import (
    GeminiAuthError,
    GeminiClient,
    GeminiError,
    GeminiResponseError,
    Source,
    Usage,
    resolve_url,
)
from vienna_daily.content.settings import (
    Category,
    ContentConfigError,
    ContentSettings,
    load_content_settings,
    load_topics,
)
from vienna_daily.content.store import FactStore, similarity
from vienna_daily.contracts import StoredFact

__all__ = [
    "Category",
    "ContentConfigError",
    "ContentSettings",
    "FactStore",
    "GeminiAuthError",
    "GeminiClient",
    "GeminiError",
    "GeminiResponseError",
    "Source",
    "StoredFact",
    "Usage",
    "load_content_settings",
    "load_topics",
    "resolve_url",
    "similarity",
]
