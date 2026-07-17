from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

FEATURE_COLUMNS = [
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_length_fwd_packets",
    "total_length_bwd_packets",
    "fwd_packet_length_mean",
    "bwd_packet_length_mean",
    "flow_bytes_per_s",
    "flow_packets_per_s",
    "flow_iat_mean",
    "fwd_iat_mean",
    "bwd_iat_mean",
    "fwd_psh_flags",
    "bwd_psh_flags",
    "fwd_urg_flags",
    "bwd_urg_flags",
    "fin_flag_count",
    "syn_flag_count",
    "rst_flag_count",
    "psh_flag_count",
    "ack_flag_count",
    "urg_flag_count",
    "down_up_ratio",
    "average_packet_size",
    "fwd_header_length",
    "bwd_header_length",
    "fwd_packets_per_s",
    "bwd_packets_per_s",
    "packet_length_mean",
    "packet_length_std",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    # Prefer a high-RPM free-tier model for demos; override in .env if needed
    groq_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_MODEL")
    force_heuristic: bool = Field(default=False, alias="FORCE_HEURISTIC")

    escalation_threshold: float = Field(default=0.55, alias="ESCALATION_THRESHOLD")
    attribution_confidence_threshold: float = Field(
        default=0.60, alias="ATTRIBUTION_CONFIDENCE_THRESHOLD"
    )
    response_auto_confidence: float = Field(default=0.60, alias="RESPONSE_AUTO_CONFIDENCE")
    response_blast_radius_max: float = Field(default=0.72, alias="RESPONSE_BLAST_RADIUS_MAX")
    session_gap_minutes: int = Field(default=15, alias="SESSION_GAP_MINUTES")

    contamination: float = 0.15
    random_state: int = 42
    max_context_requests: int = 1

    processed_csv: Path = PROCESSED_DIR / "flows_clean.csv"
    model_path: Path = MODELS_DIR / "isolation_forest.pkl"
    metrics_path: Path = MODELS_DIR / "metrics.json"
    classifier_path: Path = MODELS_DIR / "attack_classifier.pkl"
    classifier_metrics_path: Path = MODELS_DIR / "classifier_metrics.json"
    mitre_path: Path = REFERENCE_DIR / "mitre_attack.json"
    audit_log_path: Path = LOGS_DIR / "response_audit.jsonl"


def get_settings() -> Settings:
    return Settings()
