"""Campaign Reasoning — kill-chain depth + next-stage prediction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from cyber_resilience.attribution.mitre import load_mitre_table
from cyber_resilience.campaign.kill_chain import (
    KILL_CHAIN_STAGES,
    kill_chain_reference_text,
    stage_for_tactic,
    tactic_for_stage,
    technique_for_stage,
)
from cyber_resilience.campaign.linking import CampaignTimeline
from cyber_resilience.config import get_settings


@dataclass
class CampaignSummary:
    src_ip: str
    stages_seen: list[int]
    tactics_seen: list[str]
    techniques_seen: list[str]
    current_stage: int
    current_tactic: str
    predicted_next_stage: int | None
    predicted_next_tactic: str | None
    predicted_technique_id: str | None
    confidence: float
    justification: str
    source: str  # "groq" | "heuristic"
    narrative: str = ""
    event_count: int = 0
    raw_response: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CampaignReasoningAgent:
    """
    Maps an attacker's observed technique sequence onto the kill chain and
    predicts the next likely stage (Groq + rule-based fallback).
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.mitre = load_mitre_table()
        self._by_id = {t["id"]: t for t in self.mitre.get("techniques", [])}

    def reason(self, timeline: CampaignTimeline) -> CampaignSummary:
        heuristic = self._heuristic_reason(timeline)
        key = (self.settings.groq_api_key or "").strip()
        if (
            not key
            or key.startswith("your_")
            or self.settings.force_heuristic
        ):
            return heuristic

        try:
            return self._groq_reason(timeline, fallback=heuristic)
        except Exception as exc:  # noqa: BLE001 — demo resilience
            heuristic.justification = (
                f"{heuristic.justification} (Groq unavailable: {type(exc).__name__})"
            )
            heuristic.source = "heuristic-fallback"
            heuristic.narrative = self._narrative(heuristic)
            return heuristic

    def _heuristic_reason(self, timeline: CampaignTimeline) -> CampaignSummary:
        stages = sorted(
            {e.stage for e in timeline.events if e.stage is not None}
        )
        tactics = []
        techniques = []
        for e in timeline.events:
            if e.tactic and e.tactic not in tactics:
                tactics.append(e.tactic)
            if e.technique_id and e.technique_id not in techniques:
                techniques.append(e.technique_id)

        current = max(stages) if stages else 1
        next_stage = current + 1 if current < len(KILL_CHAIN_STAGES) else None
        next_tactic = tactic_for_stage(next_stage) if next_stage else None
        next_tech = technique_for_stage(next_stage) if next_stage else None

        # Confidence grows with sequence length and stage diversity, caps below LLM
        diversity = len(stages) / max(1, len(KILL_CHAIN_STAGES))
        length_factor = min(1.0, len(timeline.events) / 6.0)
        confidence = max(0.45, min(0.82, 0.40 + 0.25 * diversity + 0.20 * length_factor))

        if next_stage is None:
            justification = (
                f"Attacker reached terminal stage {current} "
                f"({tactic_for_stage(current)}). No further stage predicted."
            )
        else:
            justification = (
                f"Observed stages {stages or [current]} on kill chain. "
                f"Furthest stage is {current} ({tactic_for_stage(current)}). "
                f"Rule-based next stage is {next_stage} ({next_tactic}) "
                f"via representative technique {next_tech}."
            )

        summary = CampaignSummary(
            src_ip=timeline.src_ip,
            stages_seen=stages or [current],
            tactics_seen=tactics,
            techniques_seen=techniques,
            current_stage=current,
            current_tactic=tactic_for_stage(current),
            predicted_next_stage=next_stage,
            predicted_next_tactic=next_tactic,
            predicted_technique_id=next_tech,
            confidence=float(confidence),
            justification=justification,
            source="heuristic",
            event_count=len(timeline.events),
        )
        summary.narrative = self._narrative(summary)
        return summary

    def _groq_reason(
        self, timeline: CampaignTimeline, fallback: CampaignSummary
    ) -> CampaignSummary:
        from cyber_resilience.utils.groq_client import chat_json, parse_llm_json

        sequence = [
            {
                "timestamp": e.timestamp,
                "technique_id": e.technique_id,
                "tactic": e.tactic,
                "stage": e.stage,
                "confidence": e.confidence,
            }
            for e in timeline.events
        ]
        prompt = f"""You are a SOC campaign analyst. Given an attacker's ordered MITRE ATT&CK
technique sequence, determine how far they are in the kill chain and predict the next stage.

Return ONLY valid JSON with keys:
current_stage (int 1-7),
predicted_next_stage (int 1-7 or null if complete),
predicted_technique_id (string like T1021 or null),
confidence (0-1 float),
justification (2-4 sentences).

Attacker src_ip: {timeline.src_ip}
Observed sequence:
{json.dumps(sequence, indent=2)}

Kill-chain reference (stage order):
{kill_chain_reference_text()}

Heuristic baseline (you may refine, do not invent stages not in the reference):
current_stage={fallback.current_stage}, next={fallback.predicted_next_stage},
technique={fallback.predicted_technique_id}
"""
        text = chat_json(
            self.settings,
            system=(
                "You reconstruct ATT&CK campaigns and predict next stages. "
                "Reply with JSON only."
            ),
            user=prompt,
            max_tokens=500,
        )
        parsed = parse_llm_json(text)

        current = int(parsed.get("current_stage", fallback.current_stage))
        current = max(1, min(7, current))
        next_raw = parsed.get("predicted_next_stage", fallback.predicted_next_stage)
        next_stage = int(next_raw) if next_raw not in (None, "null", "") else None
        if next_stage is not None:
            next_stage = max(1, min(7, next_stage))
            if next_stage <= current:
                next_stage = current + 1 if current < 7 else None

        tech = parsed.get("predicted_technique_id") or (
            technique_for_stage(next_stage) if next_stage else None
        )
        if tech and tech not in self._by_id and next_stage:
            tech = technique_for_stage(next_stage)

        confidence = float(parsed.get("confidence", fallback.confidence))
        confidence = max(0.0, min(1.0, confidence))

        summary = CampaignSummary(
            src_ip=timeline.src_ip,
            stages_seen=fallback.stages_seen,
            tactics_seen=fallback.tactics_seen,
            techniques_seen=fallback.techniques_seen,
            current_stage=current,
            current_tactic=tactic_for_stage(current),
            predicted_next_stage=next_stage,
            predicted_next_tactic=tactic_for_stage(next_stage) if next_stage else None,
            predicted_technique_id=tech,
            confidence=confidence,
            justification=str(parsed.get("justification", text[:400])),
            source="groq",
            event_count=len(timeline.events),
            raw_response=text,
        )
        summary.narrative = self._narrative(summary)
        return summary

    @staticmethod
    def _narrative(summary: CampaignSummary) -> str:
        seen = " -> ".join(
            tactic_for_stage(s) for s in summary.stages_seen
        ) or summary.current_tactic
        if summary.predicted_next_stage and summary.predicted_technique_id:
            return (
                f"Attacker {summary.src_ip} has progressed through {seen}. "
                f"Predicted next move: {summary.predicted_next_tactic} "
                f"({summary.predicted_technique_id}), "
                f"confidence {summary.confidence:.2f}."
            )
        return (
            f"Attacker {summary.src_ip} has progressed through {seen}. "
            f"No further kill-chain stage predicted "
            f"(confidence {summary.confidence:.2f})."
        )

def stages_from_events(events: list[dict[str, Any]]) -> list[int]:
    stages = []
    for e in events:
        stage = e.get("stage")
        if stage is None:
            stage = stage_for_tactic(e.get("tactic"))
        if stage is not None and stage not in stages:
            stages.append(int(stage))
    return sorted(stages)
