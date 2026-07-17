from __future__ import annotations

from typing import Any, TypedDict


class PipelineState(TypedDict, total=False):
    flow_id: str
    force_escalate: bool
    context_requests: int

    # Detection
    detection: dict[str, Any]
    escalated: bool

    # Attribution
    attribution: dict[str, Any]
    needs_more_context: bool

    # Campaign
    campaign_timeline: dict[str, Any]
    campaign_summary: dict[str, Any]

    # Response
    response: dict[str, Any]

    # Control / audit trail
    path: list[str]
    error: str
