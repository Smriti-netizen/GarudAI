# GarudAI

Multi-agent cyber resilience prototype for critical infrastructure networks.

It detects behavioural anomalies in network flows, attributes them to MITRE ATT&CK techniques with a trained classifier, reconstructs multi-stage attacker campaigns, predicts the likely next kill-chain stage, and decides whether to auto-log a **simulated** containment action or escalate to a human.

```
Detection (Isolation Forest)
    → Attribution (Random Forest → MITRE mapping; Groq explains)
    → Campaign linking (src_ip + time sessions)
    → Campaign reasoning (kill-chain stage + next move)
    → Response (auto-simulate vs human gate) + audit log
```

Dashboard: Streamlit walkthrough + Campaign View.

---

## Features

| Layer | What it does |
|---|---|
| **Detection** | Isolation Forest trained on benign traffic; escalates only above a held-out calibrated threshold |
| **Attribution** | Random Forest predicts attack class → MITRE technique via `data/reference/mitre_attack.json`. Groq writes the explanation only; it does not re-pick the technique |
| **Campaign** | Groups escalated flows by `src_ip`, splits sessions on a 15-minute gap, maps tactics onto a 7-stage kill chain, predicts next stage |
| **Response** | Uses confidence × blast radius × kill-chain depth. High-risk cases go to human review. Actions are dry-run logs only |

**Out of scope:** live CVE feeds, real firewall/EDR control, full named-APT campaign IDs.

---

## Requirements

- Python 3.10+
- ~16GB RAM recommended (CPU only; no GPU)
- Optional: [Groq API key](https://console.groq.com) for LLM narratives

---

## Setup

```bash
git clone git@github.com:Smriti-netizen/GarudAI.git
cd GarudAI

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
```

Edit `.env` if you want Groq narration:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

Do **not** commit `.env`.

---

## Run

### 1. Data

Synthetic CICIDS-like data (works offline immediately):

```bash
python scripts/prepare_data.py --synthetic
```

Or real CICIDS2017: put CSVs in `data/raw/`, then:

```bash
python scripts/prepare_data.py
```

### 2. Train models

```bash
python scripts/train_detector.py      # Isolation Forest + held-out metrics → models/
python scripts/train_classifier.py    # Random Forest on attack labels → models/
```

Metrics are written to:

- `models/metrics.json` — detection (held-out test)
- `models/classifier_metrics.json` — attribution (held-out test)

### 3. CLI demo

```bash
python scripts/run_pipeline.py --demo
python scripts/smoke_test.py
```

### 4. Dashboard

```bash
streamlit run app/streamlit_app.py
```

If port 8501 is busy (another app):

```bash
streamlit run app/streamlit_app.py --server.port 8502
```

Open the URL Streamlit prints (e.g. `http://localhost:8502`).

---

## Project layout

```
app/streamlit_app.py                 # Dashboard
scripts/
  prepare_data.py                    # Raw / synthetic → processed CSV
  train_detector.py                  # Isolation Forest
  train_classifier.py                # Random Forest
  run_pipeline.py                    # One-flow LangGraph run
  smoke_test.py                      # End-to-end sanity check
src/cyber_resilience/
  detection/                         # Anomaly scoring + escalate decision
  attribution/                       # Classifier + MITRE mapping + optional Groq narrative
  campaign/                          # Session linking + kill-chain prediction
  response/                          # Simulated SOAR + JSONL audit
  graph/                             # LangGraph orchestration
data/reference/mitre_attack.json     # Techniques + label→technique hints
models/                              # Trained .pkl + metrics JSON (generated)
logs/response_audit.jsonl            # Response decisions (generated)
```

---

## Evaluation notes

- Detection threshold is calibrated on a **calibration split**, then reported on a **held-out test split** (not the same rows).
- The attribution classifier trains on **attack rows only** and is evaluated with a stratified held-out split.
- Default demo data is synthetic but CICIDS-shaped. Prefer real CICIDS CSVs under `data/raw/` for stronger claims.
- Response actions are **simulated**. Nothing is pushed to production infrastructure.

---

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | empty | Enables LLM narratives |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model id |
| `RESPONSE_AUTO_CONFIDENCE` | `0.60` | Min confidence for auto-simulate |
| `RESPONSE_BLAST_RADIUS_MAX` | `0.72` | Max blast radius for auto-simulate |
| `SESSION_GAP_MINUTES` | `15` | Campaign session split gap |
| `FORCE_HEURISTIC` | `0` | Set `1` to skip Groq (batch tests) |

---

## License

Private / hackathon prototype unless otherwise stated by the repository owner.
