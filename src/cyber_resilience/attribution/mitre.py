from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cyber_resilience.config import get_settings


def load_mitre_table(path: Path | None = None) -> dict[str, Any]:
    settings = get_settings()
    ref_path = path or settings.mitre_path
    return json.loads(ref_path.read_text(encoding="utf-8"))


def technique_catalog_text(mitre: dict[str, Any]) -> str:
    lines = []
    for t in mitre.get("techniques", []):
        lines.append(
            f"- {t['id']} | {t['name']} | tactic={t['tactic']} | "
            f"indicators={', '.join(t.get('indicators', []))} | {t['description']}"
        )
    return "\n".join(lines)


def hint_technique_for_label(mitre: dict[str, Any], label: str | None) -> str | None:
    if not label:
        return None
    hints = mitre.get("label_hints", {})
    if label in hints:
        return hints[label]
    # fuzzy: case-insensitive / partial
    lower = {k.lower(): v for k, v in hints.items()}
    return lower.get(label.lower())
