"""Small Groq helper with light retries for demo resilience."""

from __future__ import annotations

import time
from typing import Any

from cyber_resilience.config import Settings


def chat_json(
    settings: Settings,
    *,
    system: str,
    user: str,
    max_tokens: int = 400,
    retries: int = 2,
) -> str:
    """Call Groq chat completions; retry briefly on 429 rate limits."""
    from groq import Groq, RateLimitError

    client = Groq(api_key=settings.groq_api_key)
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            completion = client.chat.completions.create(
                model=settings.groq_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.1,
                max_tokens=max_tokens,
            )
            return completion.choices[0].message.content or ""
        except RateLimitError as exc:
            last_err = exc
            if attempt >= retries:
                break
            # Free-tier RPM/TPM: short backoff; TPD needs a model switch / wait
            time.sleep(2.0 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            break
    assert last_err is not None
    raise last_err


def parse_llm_json(text: str) -> dict[str, Any]:
    import json
    import re

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))
