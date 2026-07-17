"""Fixed MITRE ATT&CK kill-chain ordering used for campaign prediction."""

from __future__ import annotations

# (stage_number, tactic_name, representative_technique_id)
KILL_CHAIN_STAGES: list[tuple[int, str, str]] = [
    (1, "Discovery", "T1046"),
    (2, "Credential Access", "T1110"),
    (3, "Initial Access", "T1190"),
    (4, "Command and Control", "T1071"),
    (5, "Lateral Movement", "T1021"),
    (6, "Impact", "T1498"),
    (7, "Exfiltration", "T1041"),
]

TACTIC_TO_STAGE: dict[str, int] = {name.lower(): num for num, name, _ in KILL_CHAIN_STAGES}
STAGE_TO_TECHNIQUE: dict[int, str] = {num: tech for num, _, tech in KILL_CHAIN_STAGES}
STAGE_TO_TACTIC: dict[int, str] = {num: name for num, name, _ in KILL_CHAIN_STAGES}

# Alternate tactic spellings seen in data / LLM output
_TACTIC_ALIASES: dict[str, int] = {
    "c2": 4,
    "command & control": 4,
    "command-and-control": 4,
    "dos": 6,
    "denial of service": 6,
    "exfil": 7,
    "discovery": 1,
    "credential access": 2,
    "initial access": 3,
    "lateral movement": 5,
    "impact": 6,
    "exfiltration": 7,
}


def stage_for_tactic(tactic: str | None) -> int | None:
    if not tactic:
        return None
    key = tactic.strip().lower()
    if key in TACTIC_TO_STAGE:
        return TACTIC_TO_STAGE[key]
    if key in _TACTIC_ALIASES:
        return _TACTIC_ALIASES[key]
    for name, num in TACTIC_TO_STAGE.items():
        if name in key or key in name:
            return num
    return None


def technique_for_stage(stage: int) -> str:
    return STAGE_TO_TECHNIQUE.get(stage, "T1046")


def tactic_for_stage(stage: int) -> str:
    return STAGE_TO_TACTIC.get(stage, "Discovery")


def kill_chain_reference_text() -> str:
    lines = [
        f"{num}. {name} -> {tech}" for num, name, tech in KILL_CHAIN_STAGES
    ]
    return "\n".join(lines)
