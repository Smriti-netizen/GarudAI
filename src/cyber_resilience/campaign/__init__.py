"""Campaign linking and kill-chain reasoning (import submodules directly to avoid heavy loads)."""

__all__ = [
    "KILL_CHAIN_STAGES",
    "CampaignReasoningAgent",
    "CampaignSummary",
    "CampaignTimeline",
    "build_campaign_timelines",
    "stage_for_tactic",
    "technique_for_stage",
]


def __getattr__(name: str):
    if name in {"KILL_CHAIN_STAGES", "stage_for_tactic", "technique_for_stage"}:
        from . import kill_chain

        return getattr(kill_chain, name)
    if name in {"CampaignTimeline", "build_campaign_timelines"}:
        from . import linking

        return getattr(linking, name)
    if name in {"CampaignReasoningAgent", "CampaignSummary"}:
        from . import reasoning_agent

        return getattr(reasoning_agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
