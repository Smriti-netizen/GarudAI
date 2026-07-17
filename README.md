# GarudAI — AI-Driven Cyber Resilience

Multi-agent behavioural anomaly detection, MITRE ATT&CK technique attribution, and simulated incident-response orchestration with human-in-the-loop gates.

Built for Problem #7 (critical-infrastructure dwell-time / APT-style slow attacks): learn normal traffic, flag deviations, attribute likely ATT&CK techniques, and decide auto-log vs human escalation.

## Architecture

```
Detection Agent (Isolation Forest)
        │ escalate?
        ▼
Attribution Agent (Groq LLM + local ATT&CK table)
        │ low confidence? -> request more session context from Detection
        ▼
Campaign Linking Agent (group by src_ip, 15-min session gaps)
        ▼
Campaign Reasoning Agent (kill-chain depth + next-stage prediction)
        ▼
Response Agent (confidence x blast-radius x stage-depth -> auto or human)
        ▼
Streamlit dashboard (walkthrough + Campaign View) + JSONL audit log
```

| Agent | Decision boundary |
|---|---|
| **Detection** | Escalate only if anomaly score >= calibrated threshold |
| **Attribution** | Random Forest predicts attack class -> MITRE via `label_hints`; Groq only narrates; heuristic fallback if model missing |
| **Campaign Linking** | Reconstruct attacker timeline from many flows (not one-off alerts) |
| **Campaign Reasoning** | Furthest kill-chain stage reached + predicted next technique |
| **Response** | Auto-log simulated containment iff high confidence **and** low blast radius; else human review |

Response never controls real infrastructure — actions are dry-run logs only.

## Tech stack

- **Dataset:** CICIDS2017 (place CSVs in `data/raw/`) or synthetic CICIDS-like fallback
- **Detection:** scikit-learn Isolation Forest (CPU)
- **Orchestration:** LangGraph
- **Attribution LLM:** Groq API (heuristic offline fallback if no key / no wifi)
- **Dashboard:** Streamlit + Plotly

## Quick start (local)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # add GROQ_API_KEY if you have one

# 1) Prepare data (synthetic works immediately; omit --synthetic if CICIDS CSVs are in data/raw)
python scripts/prepare_data.py --synthetic

# 2) Train + evaluate Detection Agent (Isolation Forest)
python scripts/train_detector.py

# 3) Train + evaluate Attribution classifier (Random Forest, attack labels)
python scripts/train_classifier.py

# 4) Run one end-to-end agent path
python scripts/run_pipeline.py --demo

# 4) Dashboard
streamlit run app/streamlit_app.py
```

### Using real CICIDS2017

1. Download CICIDS2017 CSVs (e.g. Kaggle mirror of the Canadian Institute for Cybersecurity dataset).
2. Place them under `data/raw/`.
3. Run `python scripts/prepare_data.py` (no `--synthetic`).

## Project layout

```
app/streamlit_app.py          # Demo dashboard
scripts/prepare_data.py       # CICIDS or synthetic → processed CSV
scripts/train_detector.py     # Train Isolation Forest + metrics
scripts/evaluate.py           # Re-score saved model
scripts/run_pipeline.py       # CLI LangGraph run
src/cyber_resilience/
  detection/                  # Isolation Forest + Detection Agent
  attribution/                # Groq/heuristic + MITRE table
  campaign/                   # Linking + kill-chain next-stage reasoning
  response/                   # Simulated containment + audit log
  graph/                      # LangGraph wiring
data/reference/mitre_attack.json
```

## Judging narrative hooks

- **Business impact:** Same dwell-time failure mode as AIIMS 2022 / CBSE-related compromises — signature tools miss slow behavioural deviations; this system scores *normal vs abnormal*, attributes technique, and gates high-blast-radius actions to humans.
- **Innovation:** True multi-agent handoff (Attribution can request more Detection context), not a single LLM call.
- **Technical excellence:** Precision / Recall / F1 from a held-out test split (threshold calibrated on a separate calibration split — not the test set).

## Resume line

> Built a multi-agent cybersecurity system using LangGraph, where specialized agents handle behavioural anomaly detection, MITRE ATT&CK technique attribution, and response orchestration with human-in-the-loop escalation gates — evaluated on the CICIDS2017 intrusion detection benchmark.

## Assumptions

- 16GB RAM laptop is sufficient; no GPU required.
- Groq is optional at runtime; heuristic attribution keeps demos offline-safe.
- Isolation Forest is trained on BENIGN traffic only, then scored on the full mix.
- Blast radius is a simple fan-out / severity proxy for the Response gate — not a full asset CMDB model.
