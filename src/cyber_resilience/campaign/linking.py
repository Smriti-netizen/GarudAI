"""Campaign Linking — group escalated flows by attacker (src_ip) into timelines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from cyber_resilience.campaign.kill_chain import stage_for_tactic


@dataclass
class CampaignEvent:
    timestamp: str
    technique_id: str
    tactic: str
    confidence: float
    flow_id: str
    dst_ip: str = ""
    anomaly_score: float = 0.0
    stage: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignTimeline:
    src_ip: str
    session_id: int
    events: list[CampaignEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_ip": self.src_ip,
            "session_id": self.session_id,
            "events": [e.to_dict() for e in self.events],
            "techniques": [e.technique_id for e in self.events],
            "tactics": [e.tactic for e in self.events],
            "stages_reached": sorted(
                {e.stage for e in self.events if e.stage is not None}
            ),
        }


def build_campaign_timelines(
    scored_and_attributed_flows: pd.DataFrame,
    session_gap_minutes: int = 15,
) -> dict[str, list[CampaignTimeline]]:
    """
    Group escalated flows by src_ip, split sessions on idle gaps, order chronologically.

    Expected columns: src_ip, timestamp, technique_id, tactic, confidence,
    and optionally flow_id, dst_ip, anomaly_score.

    Time: O(n log n) for sort; Space: O(n).
    """
    required = {"src_ip", "timestamp", "technique_id", "tactic"}
    missing = required - set(scored_and_attributed_flows.columns)
    if missing:
        raise ValueError(f"Missing columns for campaign linking: {sorted(missing)}")

    if scored_and_attributed_flows.empty:
        return {}

    work = scored_and_attributed_flows.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["timestamp", "src_ip"])
    work["src_ip"] = work["src_ip"].astype(str)
    work["confidence"] = pd.to_numeric(work.get("confidence", 0.5), errors="coerce").fillna(0.5)
    if "flow_id" not in work.columns:
        work["flow_id"] = work.index.astype(str)
    if "dst_ip" not in work.columns:
        work["dst_ip"] = ""
    if "anomaly_score" not in work.columns:
        work["anomaly_score"] = 0.0

    gap = pd.Timedelta(minutes=session_gap_minutes)
    result: dict[str, list[CampaignTimeline]] = {}

    for src_ip, group in work.groupby("src_ip", sort=False):
        ordered = group.sort_values("timestamp")
        sessions: list[CampaignTimeline] = []
        current_events: list[CampaignEvent] = []
        session_id = 0
        prev_ts: pd.Timestamp | None = None

        for _, row in ordered.iterrows():
            ts = pd.Timestamp(row["timestamp"])
            if prev_ts is not None and (ts - prev_ts) > gap:
                if current_events:
                    sessions.append(
                        CampaignTimeline(
                            src_ip=str(src_ip),
                            session_id=session_id,
                            events=current_events,
                        )
                    )
                    session_id += 1
                    current_events = []

            tactic = str(row["tactic"])
            event = CampaignEvent(
                timestamp=ts.isoformat(),
                technique_id=str(row["technique_id"]),
                tactic=tactic,
                confidence=float(row["confidence"]),
                flow_id=str(row["flow_id"]),
                dst_ip=str(row.get("dst_ip", "")),
                anomaly_score=float(row.get("anomaly_score", 0.0)),
                stage=stage_for_tactic(tactic),
            )
            current_events.append(event)
            prev_ts = ts

        if current_events:
            sessions.append(
                CampaignTimeline(
                    src_ip=str(src_ip),
                    session_id=session_id,
                    events=current_events,
                )
            )
        if sessions:
            result[str(src_ip)] = sessions

    return result


def primary_timeline(
    timelines: dict[str, list[CampaignTimeline]],
    src_ip: str,
) -> CampaignTimeline | None:
    """Pick the richest session (most kill-chain stages, then most events)."""
    sessions = timelines.get(str(src_ip)) or []
    if not sessions:
        return None

    def _score(s: CampaignTimeline) -> tuple[int, int, str]:
        stages = {e.stage for e in s.events if e.stage is not None}
        last_ts = s.events[-1].timestamp if s.events else ""
        return (len(stages), len(s.events), last_ts)

    return max(sessions, key=_score)
