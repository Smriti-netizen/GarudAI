"""Streamlit walkthrough: anomaly -> attribution -> campaign -> response."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.campaign.kill_chain import KILL_CHAIN_STAGES  # noqa: E402
from cyber_resilience.config import get_settings
from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.agent import DetectionAgent
from cyber_resilience.detection.model import AnomalyDetector
from cyber_resilience.graph.pipeline import build_pipeline
from cyber_resilience.response.agent import ResponseAgent

st.set_page_config(
    page_title="GarudAI Cyber Resilience",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded",
)

SETTINGS = get_settings()


@st.cache_resource
def load_runtime():
    flows = load_processed()
    detector = AnomalyDetector.load()
    pipeline = build_pipeline(detector, flows)
    metrics = {}
    clf_metrics = {}
    if SETTINGS.metrics_path.exists():
        metrics = json.loads(SETTINGS.metrics_path.read_text(encoding="utf-8"))
    if SETTINGS.classifier_metrics_path.exists():
        clf_metrics = json.loads(
            SETTINGS.classifier_metrics_path.read_text(encoding="utf-8")
        )
    return flows, detector, pipeline, metrics, clf_metrics


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
            --bg: #f4f6f4;
            --surface: #ffffff;
            --text: #1a211e;
            --muted: #5c6b64;
            --line: #d5ddd8;
            --brand: #1a5c4a;
            --brand-soft: #e6f2ed;
            --accent: #b23a2a;
        }

        /* Force readable light surface even if browser/OS prefers dark */
        html, body, [data-testid="stAppViewContainer"],
        .stApp, [data-testid="stHeader"] {
            background-color: var(--bg) !important;
            color: var(--text) !important;
            font-family: 'Source Sans 3', 'Segoe UI', sans-serif !important;
        }
        [data-testid="stSidebar"] {
            background-color: var(--surface) !important;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] * {
            color: var(--text) !important;
        }
        .block-container {
            padding: 1.75rem 2.25rem 3rem 2.25rem !important;
            max-width: 1080px !important;
        }
        h1, h2, h3, p, label, span, div, li {
            color: inherit;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stCaption"] {
            color: var(--text) !important;
        }
        [data-testid="stCaption"] {
            color: var(--muted) !important;
        }
        div[data-testid="stMetricValue"] {
            color: var(--text) !important;
            font-size: 1.35rem !important;
        }
        div[data-testid="stMetricLabel"] {
            color: var(--muted) !important;
        }
        .stButton > button {
            background: var(--brand) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.55rem 1.1rem !important;
        }
        .stTabs [data-baseweb="tab"] {
            color: var(--muted) !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--brand) !important;
        }
        div[data-testid="stAlert"] {
            color: var(--text) !important;
        }

        .garud-hero {
            background: linear-gradient(135deg, #0f2e28 0%, #1a5c4a 70%);
            color: #f3faf7 !important;
            padding: 1.75rem 1.85rem;
            border-radius: 10px;
            margin-bottom: 1.75rem;
        }
        .garud-hero h1 {
            color: #f3faf7 !important;
            font-size: 1.75rem;
            margin: 0 0 0.5rem 0;
            font-weight: 700;
        }
        .garud-hero p {
            color: #d7ebe3 !important;
            margin: 0;
            max-width: 42rem;
            line-height: 1.5;
            font-size: 0.98rem;
        }

        .section-gap { margin-top: 1.5rem; margin-bottom: 0.75rem; }

        .metric-strip {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.85rem;
            margin: 1.25rem 0 1.5rem 0;
        }
        .metric-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
        .metric-card .label {
            color: var(--muted) !important;
            font-size: 0.78rem;
            margin-bottom: 0.35rem;
        }
        .metric-card .value {
            color: var(--text) !important;
            font-size: 1.2rem;
            font-weight: 700;
            font-family: 'IBM Plex Mono', monospace;
        }

        .kill-chain {
            display: grid;
            grid-template-columns: repeat(7, minmax(0, 1fr));
            gap: 0.55rem;
            margin: 1rem 0 1.5rem 0;
        }
        .kc-stage {
            text-align: center;
            padding: 0.7rem 0.35rem;
            border-radius: 8px;
            font-size: 0.72rem;
            line-height: 1.35;
            border: 1px solid var(--line);
            background: var(--surface);
            color: var(--muted) !important;
            min-height: 4.2rem;
        }
        .kc-stage.reached {
            background: var(--brand-soft);
            color: var(--brand) !important;
            border-color: #9fc4b6;
            font-weight: 600;
        }
        .kc-stage.predicted {
            background: #fff8f6;
            color: var(--accent) !important;
            border: 1px dashed #d9a59c;
            font-style: italic;
        }
        .kc-stage.current {
            outline: 2px solid var(--accent);
            outline-offset: 1px;
        }
        .narrative-box {
            background: var(--surface);
            border: 1px solid var(--line);
            border-left: 4px solid var(--brand);
            border-radius: 8px;
            padding: 1rem 1.15rem;
            color: var(--text) !important;
            margin: 0.75rem 0 1.25rem 0;
            line-height: 1.55;
        }
        .side-metric {
            font-size: 0.9rem;
            color: var(--text) !important;
            margin: 0.25rem 0;
        }
        .side-metric span {
            color: var(--muted) !important;
            display: inline-block;
            min-width: 5.5rem;
        }

        @media (max-width: 900px) {
            .metric-strip, .kill-chain {
                grid-template-columns: repeat(2, 1fr);
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_strip(items: list[tuple[str, str]]) -> None:
    n = max(1, len(items))
    cells = "".join(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>'
        for label, value in items
    )
    st.markdown(
        f'<div class="metric-strip" style="grid-template-columns:repeat({n},1fr)">'
        f"{cells}</div>",
        unsafe_allow_html=True,
    )


def narrative(text: str) -> None:
    if not text:
        return
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    st.markdown(f'<div class="narrative-box">{safe}</div>', unsafe_allow_html=True)


def main() -> None:
    inject_styles()
    st.markdown(
        """
        <div class="garud-hero">
          <h1>GarudAI</h1>
          <p>Behavioural anomaly detection, MITRE ATT&amp;CK attribution, and
          campaign next-stage prediction — with human-in-the-loop response gates.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        flows, detector, pipeline, metrics, clf_metrics = load_runtime()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "Run locally first:\n\n"
            "```\n"
            "python scripts/prepare_data.py --synthetic\n"
            "python scripts/train_detector.py\n"
            "python scripts/train_classifier.py\n"
            "```"
        )
        return

    detection_agent = DetectionAgent(detector, flows)
    scored = detection_agent.scored_flows

    with st.sidebar:
        st.markdown("### Mode")
        mode = st.radio(
            "Mode",
            ["Live walkthrough", "Campaign View", "Explore timeline", "Response audit"],
            index=0,
            label_visibility="collapsed",
        )
        st.caption("Simulated response only — no live infrastructure control.")
        if metrics or clf_metrics:
            with st.expander("Held-out model scores", expanded=False):
                if metrics:
                    st.caption("Isolation Forest (detection)")
                    st.write(
                        f"P {metrics.get('precision', 0):.3f} · "
                        f"R {metrics.get('recall', 0):.3f} · "
                        f"F1 {metrics.get('f1', 0):.3f}"
                    )
                if clf_metrics:
                    st.caption("Random Forest (attribution)")
                    st.write(
                        f"Acc {clf_metrics.get('accuracy', 0):.3f} · "
                        f"Macro-F1 {clf_metrics.get('macro_f1', 0):.3f}"
                    )

    if mode == "Live walkthrough":
        render_walkthrough(scored, detection_agent, pipeline)
    elif mode == "Campaign View":
        render_campaign_view(pipeline)
    elif mode == "Explore timeline":
        render_timeline(scored, detector)
    else:
        render_audit()


def render_kill_chain_tracker(
    stages_seen: list[int],
    current_stage: int,
    predicted_next: int | None,
) -> None:
    chips = []
    seen = set(stages_seen or [])
    for num, name, tech in KILL_CHAIN_STAGES:
        classes = ["kc-stage"]
        if num in seen:
            classes.append("reached")
        if num == current_stage:
            classes.append("current")
        if predicted_next and num == predicted_next and num not in seen:
            classes.append("predicted")
            label = f"<strong>{num}</strong><br/>{name}<br/>pred · {tech}"
        else:
            label = f"<strong>{num}</strong><br/>{name}<br/>{tech}"
        chips.append(f'<div class="{" ".join(classes)}">{label}</div>')
    st.markdown(f'<div class="kill-chain">{"".join(chips)}</div>', unsafe_allow_html=True)


def render_campaign_view(pipeline) -> None:
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.subheader("Campaign View")
    st.caption("One attacker timeline across the ATT&CK kill chain, with next-stage prediction.")

    with st.spinner("Linking campaigns..."):
        campaigns = pipeline.get_all_campaign_summaries()

    if not campaigns:
        st.warning("No campaigns found. Regenerate synthetic data and retrain.")
        return

    preferred = [
        ip
        for ip in ["192.168.10.201", "192.168.10.202", "192.168.10.203", "192.168.10.204"]
        if ip in campaigns
    ]
    other = sorted(
        set(campaigns) - set(preferred),
        key=lambda ip: -campaigns[ip]["summary"]["event_count"],
    )
    src_ip = st.selectbox("Attacker source IP", preferred + other)
    summary = campaigns[src_ip]["summary"]
    timeline = campaigns[src_ip]["timeline"]

    metric_strip(
        [
            ("Events", str(summary.get("event_count", 0))),
            ("Current stage", f"{summary.get('current_stage', 0)} / 7"),
            ("Predicted next", summary.get("predicted_next_tactic") or "—"),
            ("Confidence", f"{summary.get('confidence', 0):.2f}"),
        ]
    )

    st.markdown("**Kill-chain progress**")
    render_kill_chain_tracker(
        stages_seen=summary.get("stages_seen") or [],
        current_stage=int(summary.get("current_stage") or 1),
        predicted_next=summary.get("predicted_next_stage"),
    )
    narrative(summary.get("narrative") or summary.get("justification", ""))

    events = timeline.get("events") or []
    if not events:
        return

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(len(events))),
            y=[e.get("stage") or 0 for e in events],
            mode="lines+markers",
            marker=dict(size=11, color="#1a5c4a"),
            line=dict(color="#1a5c4a", width=2),
            text=[f"{e.get('technique_id')} ({e.get('tactic')})" for e in events],
            hovertemplate="%{text}<br>stage=%{y}<extra></extra>",
            name="Observed",
        )
    )
    pred = summary.get("predicted_next_stage")
    if pred:
        fig.add_trace(
            go.Scatter(
                x=[len(events)],
                y=[pred],
                mode="markers",
                marker=dict(size=13, color="#b23a2a", symbol="diamond-open"),
                name=f"Predicted: {summary.get('predicted_technique_id')}",
            )
        )
    fig.update_layout(
        margin=dict(l=40, r=20, t=30, b=40),
        xaxis_title="Event order",
        yaxis_title="Kill-chain stage",
        yaxis=dict(tickmode="linear", dtick=1, range=[0.5, 7.5]),
        template="plotly_white",
        paper_bgcolor="#f4f6f4",
        plot_bgcolor="#ffffff",
        font=dict(color="#1a211e"),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Session events", expanded=False):
        st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)


def render_walkthrough(scored: pd.DataFrame, detection_agent: DetectionAgent, pipeline) -> None:
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.subheader("Live walkthrough")
    st.caption("Run one flow through detection → attribution → campaign → response.")

    attacks = scored[scored["is_attack"] == 1].copy()
    if attacks.empty:
        st.warning("No attack-labeled rows in the processed set.")
        return

    campaign_ips = {"192.168.10.201", "192.168.10.202", "192.168.10.203", "192.168.10.204"}
    preferred = attacks[attacks["src_ip"].astype(str).isin(campaign_ips)]
    label_options = sorted(attacks["label"].unique().tolist())

    left, right = st.columns([1, 1], gap="large")
    with left:
        prefer_campaign = st.checkbox(
            "Prefer campaign attackers", value=not preferred.empty
        )
        label_filter = st.selectbox(
            "Attack family", ["(auto strongest)"] + label_options
        )
    with right:
        pool = preferred if prefer_campaign and not preferred.empty else attacks
        if label_filter != "(auto strongest)":
            filtered = pool[pool["label"] == label_filter]
            pool = filtered if not filtered.empty else attacks[attacks["label"] == label_filter]
        default_id = str(
            pool.sort_values("anomaly_score", ascending=False).iloc[0]["flow_id"]
        )
        flow_ids = pool.sort_values("anomaly_score", ascending=False)["flow_id"].astype(str).tolist()
        flow_id = st.selectbox("Flow ID", flow_ids, index=flow_ids.index(default_id))

    st.markdown("")
    if st.button("Run multi-agent pipeline", type="primary"):
        with st.spinner("Running agents..."):
            st.session_state["last_result"] = pipeline.run(flow_id)

    result = st.session_state.get("last_result")
    if not result:
        st.info("Click **Run multi-agent pipeline** to execute the graph.")
        return

    det = result.get("detection") or {}
    attr = result.get("attribution") or {}
    campaign = result.get("campaign_summary") or {}
    resp = result.get("response") or {}

    st.caption("Agent path: " + " → ".join(result.get("path", [])))
    metric_strip(
        [
            ("Anomaly", f"{det.get('anomaly_score', 0):.3f}"),
            ("Technique", attr.get("technique_id", "—")),
            ("Campaign", f"{campaign.get('current_stage', '—')}/7" if campaign else "—"),
            ("Next", (campaign.get("predicted_next_tactic") or "—")[:18]),
        ]
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Detection", "Attribution", "Campaign", "Response"])
    with tab1:
        narrative(det.get("reason", ""))
        st.write(
            {
                "flow_id": det.get("flow_id"),
                "src_ip": det.get("src_ip"),
                "dst_ip": det.get("dst_ip"),
                "label": det.get("label"),
                "escalate": det.get("escalate"),
            }
        )

    with tab2:
        if not attr:
            st.write("Not escalated — Attribution skipped.")
        else:
            st.markdown(
                f"**{attr.get('technique_id')} — {attr.get('technique_name')}** "
                f"({attr.get('tactic')})"
            )
            if attr.get("predicted_label"):
                st.caption(f"Classifier label: {attr.get('predicted_label')}")
            narrative(attr.get("justification", ""))
            st.caption(f"Source: {attr.get('source')}")
            if attr.get("candidates"):
                with st.expander("Top class probabilities", expanded=False):
                    st.dataframe(
                        pd.DataFrame(attr["candidates"]),
                        hide_index=True,
                        use_container_width=True,
                    )

    with tab3:
        if not campaign:
            st.write("No campaign summary.")
        else:
            render_kill_chain_tracker(
                stages_seen=campaign.get("stages_seen") or [],
                current_stage=int(campaign.get("current_stage") or 1),
                predicted_next=campaign.get("predicted_next_stage"),
            )
            narrative(campaign.get("narrative", ""))
            with st.expander("Campaign justification", expanded=False):
                st.write(campaign.get("justification", ""))
            tl = result.get("campaign_timeline") or {}
            if tl.get("events"):
                with st.expander("Linked events", expanded=False):
                    st.dataframe(
                        pd.DataFrame(tl["events"]),
                        use_container_width=True,
                        hide_index=True,
                    )

    with tab4:
        if not resp:
            st.write("No response decision.")
        else:
            if resp.get("escalate_to_human"):
                st.warning(resp.get("reason", "Escalated to human review."))
            else:
                st.success(resp.get("reason", "Auto simulated containment logged."))
            st.markdown(f"**Action:** `{resp.get('action')}`")
            st.markdown(f"**Blast radius:** `{resp.get('blast_radius', 0):.2f}`")
            if resp.get("simulated_action"):
                st.code(resp["simulated_action"])


def render_timeline(scored: pd.DataFrame, detector: AnomalyDetector) -> None:
    st.subheader("Anomaly timeline")
    sample = scored.sample(n=min(2500, len(scored)), random_state=42).sort_values("timestamp")
    fig = px.scatter(
        sample,
        x="timestamp",
        y="anomaly_score",
        color=sample["is_attack"].map({0: "Benign", 1: "Attack"}),
        hover_data=["flow_id", "src_ip", "label"],
        color_discrete_map={"Benign": "#5b8a8a", "Attack": "#b23a2a"},
    )
    fig.add_hline(
        y=detector.score_threshold,
        line_dash="dash",
        line_color="#1a5c4a",
        annotation_text="threshold",
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#f4f6f4",
        plot_bgcolor="#ffffff",
        font=dict(color="#1a211e"),
        height=440,
        margin=dict(l=40, r=20, t=20, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Label distribution", expanded=False):
        dist = (
            scored.groupby("label")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        st.dataframe(dist, use_container_width=True, hide_index=True)


def render_audit() -> None:
    st.subheader("Response audit")
    agent = ResponseAgent()
    records = agent.read_audit_log(limit=200)
    if not records:
        st.info("No audit entries yet. Run a walkthrough first.")
        return
    df = pd.DataFrame(records)
    auto = int((~df["escalate_to_human"]).sum()) if "escalate_to_human" in df else 0
    human = int(df["escalate_to_human"].sum()) if "escalate_to_human" in df else 0
    metric_strip(
        [
            ("Auto-simulated", str(auto)),
            ("Human escalated", str(human)),
            ("Total logged", str(len(df))),
        ]
    )
    st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
