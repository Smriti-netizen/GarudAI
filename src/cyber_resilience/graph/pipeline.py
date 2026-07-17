from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from langgraph.graph import END, StateGraph

from cyber_resilience.attribution.agent import AttributionAgent
from cyber_resilience.campaign.linking import (
    CampaignTimeline,
    build_campaign_timelines,
    primary_timeline,
)
from cyber_resilience.campaign.reasoning_agent import CampaignReasoningAgent
from cyber_resilience.config import get_settings
from cyber_resilience.detection.agent import DetectionAgent
from cyber_resilience.detection.model import AnomalyDetector
from cyber_resilience.graph.state import PipelineState
from cyber_resilience.response.agent import ResponseAgent


class CyberResiliencePipeline:
    """
    LangGraph: Detection -> Attribution <-> Detection
               -> Campaign Linking -> Campaign Reasoning -> Response
    """

    def __init__(
        self,
        detector: AnomalyDetector,
        flows: pd.DataFrame,
    ) -> None:
        self.settings = get_settings()
        self.detection_agent = DetectionAgent(detector, flows)
        self.attribution_agent = AttributionAgent()
        self.campaign_agent = CampaignReasoningAgent()
        self.response_agent = ResponseAgent()
        self._attributed_cache: pd.DataFrame | None = None
        self._timelines_cache: dict[str, list[CampaignTimeline]] | None = None
        self.graph = self._build_graph()

    def _build_graph(self):
        g: StateGraph = StateGraph(PipelineState)
        g.add_node("detection", self._detection_node)
        g.add_node("attribution", self._attribution_node)
        g.add_node("request_context", self._request_context_node)
        g.add_node("campaign_linking", self._campaign_linking_node)
        g.add_node("campaign_reasoning", self._campaign_reasoning_node)
        g.add_node("response", self._response_node)

        g.set_entry_point("detection")
        g.add_conditional_edges(
            "detection",
            self._after_detection,
            {"attribution": "attribution", "end": END},
        )
        g.add_conditional_edges(
            "attribution",
            self._after_attribution,
            {
                "request_context": "request_context",
                "campaign_linking": "campaign_linking",
            },
        )
        g.add_edge("request_context", "detection")
        g.add_edge("campaign_linking", "campaign_reasoning")
        g.add_edge("campaign_reasoning", "response")
        g.add_edge("response", END)
        return g.compile()

    def _detection_node(self, state: PipelineState) -> dict[str, Any]:
        flow_id = state["flow_id"]
        force = bool(state.get("force_escalate", False))
        decision = self.detection_agent.decide(flow_id, force_escalate=force)
        path = list(state.get("path", []))
        path.append("detection")
        return {
            "detection": decision.to_dict(),
            "escalated": decision.escalate,
            "force_escalate": False,
            "path": path,
        }

    def _attribution_node(self, state: PipelineState) -> dict[str, Any]:
        det = state["detection"]
        context_enriched = int(state.get("context_requests", 0)) > 0
        result = self.attribution_agent.attribute(
            features=det.get("features", {}),
            anomaly_score=float(det.get("anomaly_score", 0.0)),
            src_ip=str(det.get("src_ip", "")),
            dst_ip=str(det.get("dst_ip", "")),
            label_hint=None,
            session_context=det.get("session_context") or [],
            context_enriched=context_enriched,
        )
        path = list(state.get("path", []))
        path.append("attribution")
        return {
            "attribution": result.to_dict(),
            "needs_more_context": result.needs_more_context,
            "path": path,
        }

    def _request_context_node(self, state: PipelineState) -> dict[str, Any]:
        path = list(state.get("path", []))
        path.append("request_context")
        return {
            "context_requests": int(state.get("context_requests", 0)) + 1,
            "force_escalate": True,
            "path": path,
        }

    def _campaign_linking_node(self, state: PipelineState) -> dict[str, Any]:
        det = state["detection"]
        attr = state["attribution"]
        src_ip = str(det.get("src_ip", ""))
        self._ensure_campaign_index()
        assert self._attributed_cache is not None

        # Overlay the live attribution for the current flow onto the bulk index
        cache = self._attributed_cache.copy()
        mask = cache["flow_id"].astype(str) == str(det.get("flow_id"))
        if mask.any():
            cache.loc[mask, "technique_id"] = attr["technique_id"]
            cache.loc[mask, "tactic"] = attr["tactic"]
            cache.loc[mask, "confidence"] = float(attr["confidence"])
        else:
            cache = pd.concat(
                [
                    cache,
                    pd.DataFrame(
                        [
                            {
                                "flow_id": str(det.get("flow_id")),
                                "src_ip": src_ip,
                                "dst_ip": str(det.get("dst_ip", "")),
                                "timestamp": self._flow_timestamp(str(det.get("flow_id"))),
                                "anomaly_score": float(det.get("anomaly_score", 0.0)),
                                "technique_id": attr["technique_id"],
                                "tactic": attr["tactic"],
                                "confidence": float(attr["confidence"]),
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

        timelines = build_campaign_timelines(
            cache,
            session_gap_minutes=self.settings.session_gap_minutes,
        )
        self._timelines_cache = timelines
        timeline = primary_timeline(timelines, src_ip)
        path = list(state.get("path", []))
        path.append("campaign_linking")
        return {
            "campaign_timeline": timeline.to_dict() if timeline else {},
            "path": path,
        }

    def _campaign_reasoning_node(self, state: PipelineState) -> dict[str, Any]:
        tl = state.get("campaign_timeline") or {}
        events = tl.get("events") or []
        if not events:
            # Minimal single-event timeline from current attribution
            det = state["detection"]
            attr = state["attribution"]
            from cyber_resilience.campaign.kill_chain import stage_for_tactic
            from cyber_resilience.campaign.linking import CampaignEvent, CampaignTimeline

            timeline = CampaignTimeline(
                src_ip=str(det.get("src_ip", "")),
                session_id=0,
                events=[
                    CampaignEvent(
                        timestamp=str(self._flow_timestamp(str(det.get("flow_id")))),
                        technique_id=attr["technique_id"],
                        tactic=attr["tactic"],
                        confidence=float(attr["confidence"]),
                        flow_id=str(det.get("flow_id")),
                        dst_ip=str(det.get("dst_ip", "")),
                        anomaly_score=float(det.get("anomaly_score", 0.0)),
                        stage=stage_for_tactic(attr.get("tactic")),
                    )
                ],
            )
        else:
            from cyber_resilience.campaign.linking import CampaignEvent, CampaignTimeline

            timeline = CampaignTimeline(
                src_ip=str(tl.get("src_ip", "")),
                session_id=int(tl.get("session_id", 0)),
                events=[CampaignEvent(**e) for e in events],
            )

        summary = self.campaign_agent.reason(timeline)
        path = list(state.get("path", []))
        path.append("campaign_reasoning")
        return {"campaign_summary": summary.to_dict(), "path": path}

    def _response_node(self, state: PipelineState) -> dict[str, Any]:
        det = state["detection"]
        attr = state["attribution"]
        campaign = state.get("campaign_summary") or {}
        decision = self.response_agent.decide(
            technique_id=attr["technique_id"],
            technique_name=attr["technique_name"],
            confidence=float(attr["confidence"]),
            anomaly_score=float(det.get("anomaly_score", 0.0)),
            src_ip=str(det.get("src_ip", "")),
            dst_ip=str(det.get("dst_ip", "")),
            session_context=det.get("session_context") or [],
            justification=attr.get("justification", ""),
            campaign_summary=campaign,
        )
        path = list(state.get("path", []))
        path.append("response")
        return {"response": decision.to_dict(), "path": path}

    def _after_detection(self, state: PipelineState) -> Literal["attribution", "end"]:
        return "attribution" if state.get("escalated") else "end"

    def _after_attribution(
        self, state: PipelineState
    ) -> Literal["request_context", "campaign_linking"]:
        requests = int(state.get("context_requests", 0))
        if (
            state.get("needs_more_context")
            and requests < self.settings.max_context_requests
        ):
            return "request_context"
        return "campaign_linking"

    def _ensure_campaign_index(self) -> None:
        """Bulk-attribute escalated flows once for campaign linking (no Groq)."""
        if self._attributed_cache is not None:
            return

        scored = self.detection_agent.scored_flows
        escalated = scored[scored["predicted_attack"] == 1].copy()
        if escalated.empty:
            # Fall back to true attacks so Campaign View is never empty in demos
            escalated = scored[scored["is_attack"] == 1].copy()

        from cyber_resilience.attribution.mitre import hint_technique_for_label

        rows: list[dict[str, Any]] = []
        clf = self.attribution_agent.classifier
        if clf is not None and not escalated.empty:
            preds = clf.predict_proba_frame(escalated)
            for (_, row), pred in zip(escalated.iterrows(), preds):
                tech_id = hint_technique_for_label(
                    self.attribution_agent.mitre, pred.predicted_label
                ) or "T1046"
                meta = self.attribution_agent._by_id.get(tech_id) or {
                    "tactic": "Discovery",
                    "name": tech_id,
                }
                conf = max(
                    0.0,
                    min(0.99, 0.85 * pred.confidence + 0.15 * float(row["anomaly_score"])),
                )
                rows.append(
                    {
                        "flow_id": str(row["flow_id"]),
                        "src_ip": str(row.get("src_ip", "")),
                        "dst_ip": str(row.get("dst_ip", "")),
                        "timestamp": row.get("timestamp"),
                        "anomaly_score": float(row["anomaly_score"]),
                        "technique_id": tech_id,
                        "tactic": meta["tactic"],
                        "confidence": float(conf),
                        "label": str(row.get("label", "")),
                    }
                )
        else:
            feature_cols = self.detection_agent.detector.feature_columns
            for _, row in escalated.iterrows():
                features = {
                    c: float(row[c]) for c in feature_cols if c in row.index
                }
                attr = self.attribution_agent._heuristic_attribute(
                    features=features,
                    anomaly_score=float(row["anomaly_score"]),
                    label_hint=None,
                    session_context=[],
                    context_enriched=True,
                )
                rows.append(
                    {
                        "flow_id": str(row["flow_id"]),
                        "src_ip": str(row.get("src_ip", "")),
                        "dst_ip": str(row.get("dst_ip", "")),
                        "timestamp": row.get("timestamp"),
                        "anomaly_score": float(row["anomaly_score"]),
                        "technique_id": attr.technique_id,
                        "tactic": attr.tactic,
                        "confidence": float(attr.confidence),
                        "label": str(row.get("label", "")),
                    }
                )
        self._attributed_cache = pd.DataFrame(rows)

    def _flow_timestamp(self, flow_id: str) -> pd.Timestamp:
        scored = self.detection_agent.scored_flows
        hits = scored[scored["flow_id"].astype(str) == str(flow_id)]
        if hits.empty or "timestamp" not in hits.columns:
            return pd.Timestamp("2017-07-07")
        return pd.Timestamp(hits.iloc[0]["timestamp"])

    def get_all_campaign_summaries(self) -> dict[str, dict[str, Any]]:
        """For Streamlit Campaign View: primary timeline + reasoning per attacker."""
        self._ensure_campaign_index()
        assert self._attributed_cache is not None
        timelines = build_campaign_timelines(
            self._attributed_cache,
            session_gap_minutes=self.settings.session_gap_minutes,
        )
        self._timelines_cache = timelines
        summaries: dict[str, dict[str, Any]] = {}
        for src_ip in timelines:
            tl = primary_timeline(timelines, src_ip)
            if not tl or not tl.events:
                continue
            # Heuristic only for dashboard bulk view (avoid N Groq calls)
            summary = self.campaign_agent._heuristic_reason(tl)
            summaries[src_ip] = {
                "timeline": tl.to_dict(),
                "summary": summary.to_dict(),
            }
        return summaries

    def run(self, flow_id: str) -> PipelineState:
        result = self.graph.invoke(
            {
                "flow_id": flow_id,
                "force_escalate": False,
                "context_requests": 0,
                "path": [],
            }
        )
        return result  # type: ignore[return-value]


def build_pipeline(detector: AnomalyDetector, flows: pd.DataFrame) -> CyberResiliencePipeline:
    return CyberResiliencePipeline(detector, flows)


def run_pipeline_for_flow(
    detector: AnomalyDetector,
    flows: pd.DataFrame,
    flow_id: str,
) -> PipelineState:
    return build_pipeline(detector, flows).run(flow_id)
