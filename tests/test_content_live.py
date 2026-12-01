"""Optional live check against the real Gemini API.

Marked `live`: skipped by default (pyproject addopts `-m 'not live'`) and never run in CI.
Run on purpose with:  .venv\\Scripts\\python.exe -m pytest -m live --no-cov
It needs GEMINI_API_KEY in .env, makes one grounded call, and never prints the key.
"""

from __future__ import annotations

import pytest

from vienna_daily.content.gemini import ENV_NAME, GeminiClient
from vienna_daily.content.settings import load_content_settings
from vienna_daily.core import load_config


@pytest.mark.live
def test_live_grounded_research() -> None:
    config = load_config()
    if not config.secrets.get(ENV_NAME):
        pytest.skip(f"{ENV_NAME} is not set in .env")
    client = GeminiClient.from_config(config, load_content_settings())
    result = client.research("How long is the Ringstrasse in Vienna? Answer in one sentence.")
    assert result.text
    assert result.sources
