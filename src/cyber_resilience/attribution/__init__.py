"""Attribution package — lazy exports to keep Streamlit startup light."""

__all__ = [
    "AttackClassifier",
    "AttributionAgent",
    "AttributionResult",
    "ClassifierMetrics",
    "ClassifierPrediction",
]


def __getattr__(name: str):
    if name in {"AttributionAgent", "AttributionResult"}:
        from . import agent

        return getattr(agent, name)
    if name in {"AttackClassifier", "ClassifierMetrics", "ClassifierPrediction"}:
        from . import classifier

        return getattr(classifier, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
