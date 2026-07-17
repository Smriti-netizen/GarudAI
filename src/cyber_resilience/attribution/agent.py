from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from cyber_resilience.attribution.classifier import AttackClassifier
from cyber_resilience.attribution.mitre import (
    hint_technique_for_label,
    load_mitre_table,
)
from cyber_resilience.config import get_settings


@dataclass
class AttributionResult:
    technique_id: str
    technique_name: str
    tactic: str
    confidence: float
    justification: str
    needs_more_context: bool
    source: str  # "classifier" | "classifier+groq" | "heuristic" | ...
    raw_response: str = ""
    predicted_label: str | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "technique_id": self.technique_id,
            "technique_name": self.technique_name,
            "tactic": self.tactic,
            "confidence": self.confidence,
            "justification": self.justification,
            "needs_more_context": self.needs_more_context,
            "source": self.source,
            "predicted_label": self.predicted_label,
            "candidates": self.candidates,
        }


class AttributionAgent:
    """
    Agent 2 — maps escalated anomalies to MITRE ATT&CK techniques.

    Preferred path: supervised Random Forest predicts the CICIDS attack label,
    label_hints maps it to a technique, and Groq (if available) only narrates why.
    Fallback: hand-tuned heuristics when the classifier artifact is missing.
    """

    def __init__(self, classifier: AttackClassifier | None = None) -> None:
        self.settings = get_settings()
        self.mitre = load_mitre_table()
        self._by_id = {t["id"]: t for t in self.mitre.get("techniques", [])}
        self.classifier = classifier if classifier is not None else AttackClassifier.try_load()

    def attribute(
        self,
        *,
        features: dict[str, float],
        anomaly_score: float,
        src_ip: str,
        dst_ip: str,
        label_hint: str | None = None,
        session_context: list[dict[str, Any]] | None = None,
        context_enriched: bool = False,
    ) -> AttributionResult:
        # 1) Supervised classifier (real model) when available
        if self.classifier is not None:
            ml_result = self._classifier_attribute(
                features=features,
                anomaly_score=anomaly_score,
                context_enriched=context_enriched,
            )
            key = (self.settings.groq_api_key or "").strip()
            if (
                key
                and not key.startswith("your_")
                and not self.settings.force_heuristic
            ):
                try:
                    narrative = self._groq_narrate(
                        features=features,
                        anomaly_score=anomaly_score,
                        src_ip=src_ip,
                        dst_ip=dst_ip,
                        technique_id=ml_result.technique_id,
                        technique_name=ml_result.technique_name,
                        predicted_label=ml_result.predicted_label or "",
                        confidence=ml_result.confidence,
                        session_context=session_context or [],
                    )
                    ml_result.justification = narrative
                    ml_result.source = "classifier+groq"
                    ml_result.raw_response = narrative
                except Exception:  # noqa: BLE001 — keep ML decision even if LLM fails
                    ml_result.source = "classifier"
            return ml_result

        # 2) Heuristic fallback (no trained classifier on disk)
        return self._heuristic_attribute(
            features=features,
            anomaly_score=anomaly_score,
            label_hint=label_hint,
            session_context=session_context or [],
            context_enriched=context_enriched,
        )

    def _classifier_attribute(
        self,
        *,
        features: dict[str, float],
        anomaly_score: float,
        context_enriched: bool,
    ) -> AttributionResult:
        assert self.classifier is not None
        pred = self.classifier.predict_proba_row(features)
        tech_id = hint_technique_for_label(self.mitre, pred.predicted_label) or "T1046"
        if tech_id not in self._by_id:
            tech_id = "T1046"
        meta = self._by_id[tech_id]
        confidence = float(pred.confidence)
        # Slightly boost confidence when detector score is also extreme
        confidence = max(0.0, min(0.99, 0.85 * confidence + 0.15 * anomaly_score))

        candidates = []
        for label, prob in list(pred.probabilities.items())[:5]:
            tid = hint_technique_for_label(self.mitre, label) or "T1046"
            candidates.append(
                {
                    "label": label,
                    "technique_id": tid,
                    "score": float(prob),
                    "name": self._by_id.get(tid, {}).get("name", tid),
                }
            )

        needs = (
            not context_enriched
            and confidence < self.settings.attribution_confidence_threshold
        )
        justification = (
            f"Random Forest predicted attack class '{pred.predicted_label}' "
            f"(P={pred.confidence:.2f}) -> {tech_id} ({meta['name']})."
        )
        return AttributionResult(
            technique_id=tech_id,
            technique_name=meta["name"],
            tactic=meta["tactic"],
            confidence=confidence,
            justification=justification,
            needs_more_context=needs,
            source="classifier",
            predicted_label=pred.predicted_label,
            candidates=candidates,
        )

    def _groq_narrate(
        self,
        *,
        features: dict[str, float],
        anomaly_score: float,
        src_ip: str,
        dst_ip: str,
        technique_id: str,
        technique_name: str,
        predicted_label: str,
        confidence: float,
        session_context: list[dict[str, Any]],
    ) -> str:
        """LLM explains an already-decided technique — does not re-choose it."""
        from cyber_resilience.utils.groq_client import chat_json, parse_llm_json

        salient = self._salient_features(features)
        prompt = f"""A supervised classifier already decided this anomalous flow maps to
MITRE technique {technique_id} ({technique_name}), from CICIDS label '{predicted_label}'
with model confidence {confidence:.2f}.

Write a brief SOC-facing explanation of WHY the flow features are consistent with that
technique. Do NOT suggest a different technique.

Return ONLY JSON: {{"justification": "2-3 sentences"}}

Anomaly score: {anomaly_score:.3f}
Source IP: {src_ip}
Destination IP: {dst_ip}
Salient features: {json.dumps(salient)}
Recent session context (sample): {json.dumps(session_context[:5])}
"""
        text = chat_json(
            self.settings,
            system=(
                "You explain fixed ATT&CK attributions for analysts. "
                "Never change the technique. Reply with JSON only."
            ),
            user=prompt,
            max_tokens=220,
        )
        parsed = parse_llm_json(text)
        return str(parsed.get("justification", text.strip()))

    def _heuristic_attribute(
        self,
        *,
        features: dict[str, float],
        anomaly_score: float,
        label_hint: str | None,
        session_context: list[dict[str, Any]],
        context_enriched: bool,
    ) -> AttributionResult:
        hinted = hint_technique_for_label(self.mitre, label_hint)
        scores: dict[str, float] = {tid: 0.0 for tid in self._by_id}

        syn = features.get("syn_flag_count", 0.0)
        pps = features.get("flow_packets_per_s", 0.0)
        bps = features.get("flow_bytes_per_s", 0.0)
        dur = features.get("flow_duration", 0.0)
        fwd = features.get("total_length_fwd_packets", 0.0)
        fwd_pkts = features.get("total_fwd_packets", 0.0)
        ratio = features.get("down_up_ratio", 1.0)
        avg_size = features.get("average_packet_size", 0.0)
        psh = features.get("psh_flag_count", 0.0)

        if syn > 2 and pps > 80 and bps < 2e5 and fwd_pkts < 20:
            scores["T1046"] += 0.6
        if pps > 1000 or bps > 1e6:
            scores["T1498"] += 0.7
            scores["T1499"] += 0.55
        elif pps > 400 or bps > 3e5:
            scores["T1499"] += 0.45
            scores["T1498"] += 0.35
        if dur > 1e6 and 10 < pps < 200 and bps < 5e4:
            scores["T1095"] += 0.45
            scores["T1071"] += 0.3
        if fwd > 5e4 and ratio < 0.4 and pps < 500:
            scores["T1041"] += 0.5
            scores["T1048"] += 0.4
        if 40 < pps < 400 and psh > 5 and avg_size < 250:
            scores["T1110"] += 0.45
        if avg_size > 300 and psh > 4 and bps < 2e5:
            scores["T1190"] += 0.4

        if session_context:
            syn_mean = sum(c.get("syn_flag_count", 0) for c in session_context) / max(
                1, len(session_context)
            )
            dst_fanout = len({c.get("dst_ip") for c in session_context if c.get("dst_ip")})
            if syn_mean > 1.5 and bps < 2e5:
                scores["T1046"] += 0.15
            if dst_fanout >= 8:
                scores["T1046"] += 0.1
            if context_enriched:
                for k in scores:
                    scores[k] *= 1.05

        if hinted and hinted in scores:
            scores[hinted] += 0.65

        best_id = max(scores, key=scores.get)
        best_score = scores[best_id]
        confidence = max(0.35, min(0.95, 0.40 * best_score + 0.40 * anomaly_score))
        if hinted == best_id:
            confidence = max(confidence, 0.78)
        if context_enriched:
            confidence = min(0.95, confidence + 0.12)

        meta = self._by_id[best_id]
        needs = (
            not context_enriched
            and confidence < self.settings.attribution_confidence_threshold
        )
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
        candidates = [
            {"technique_id": tid, "score": sc, "name": self._by_id[tid]["name"]}
            for tid, sc in ranked
        ]
        justification = (
            f"Heuristic mapping selected {best_id} ({meta['name']}) based on "
            f"SYN={syn:.1f}, packets/s={pps:.1f}, bytes/s={bps:.1f}, "
            f"duration={dur:.0f}, anomaly_score={anomaly_score:.3f}."
        )
        if hinted:
            justification += f" Dataset label hint '{label_hint}' -> {hinted}."
        return AttributionResult(
            technique_id=best_id,
            technique_name=meta["name"],
            tactic=meta["tactic"],
            confidence=float(confidence),
            justification=justification,
            needs_more_context=needs,
            source="heuristic",
            candidates=candidates,
        )

    @staticmethod
    def _salient_features(features: dict[str, float], k: int = 12) -> dict[str, float]:
        ranked = sorted(features.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return {k_: float(v_) for k_, v_ in ranked[:k]}
