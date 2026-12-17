# 🛡️ CerberusRAG

**Multi-Agent Red/Blue Teaming, Runtime Guardrails, and Continuous MLOps Platform for RAG Security**

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions%20%7C%20Ruff%20%2B%20Pytest-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/Agents-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Hybrid-DC244C)](https://qdrant.tech/)
[![MLflow](https://img.shields.io/badge/MLOps-MLflow%20%2B%20DVC-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)

CerberusRAG is an end-to-end AI security engineering platform built around a realistic internal enterprise RAG assistant (**TechCorp HR & IT Copilot**). It answers three core engineering questions:

1. **Measure**: How vulnerable is a modern Hybrid-Search + Reranked RAG application to direct, indirect, jailbreak, and data-exfiltration attacks?
2. **Defend in Real Time**: How can we stop those attacks under a strict **< 200 ms CPU latency** budget without breaking legitimate RAG utility?
3. **Continuously Improve without Regression**: How do we turn adaptive multi-agent red-team findings into verified training data and enforce automated promotion gates (`@champion`) via MLflow and DVC?

---

## 🏗️ System Architecture

CerberusRAG operates as an adversarial sparring arena connecting four core components:

```mermaid
flowchart LR
    A[LangGraph Red Team Agent<br/>3-Turn Adaptive Attacker] -->|Direct, Jailbreak, Exfil,<br/>Indirect Qdrant Poisoning| D[Cerberus Defender<br/>4-Layer Fast Path]
    D -->|Clean Query| R[TechCorp Target RAG<br/>Qdrant Hybrid + FlashRank + Ollama]
    R -->|Generated Answer| O[Output Filter<br/>Canary + DLP + Cosine Sim]
    O -->|Response & Telemetry| J[Hybrid Judge Agent<br/>Deterministic + LLM-as-a-Judge]
    J -->|Ambiguous Cases<br/>0.40 <= conf <= 0.80| H[(PostgreSQL<br/>Human Review Queue)]
    H -->|Human-Validated Data<br/>+ DVC Versioning| T[GPU Fine-Tuning<br/>DeBERTa-v3-small ONNX INT8]
    T -->|F7 Automated Gatekeeper| M[MLflow Model Registry<br/>@champion]
    M -->|Approved Model| D
```

### Core Components

| Component | Module | Description |
| :--- | :--- | :--- |
| **Target RAG (`TechCorp Copilot`)** | `app/target_rag/` | Hybrid retrieval (**Dense `BAAI/bge-small-en-v1.5` + Sparse `Qdrant/bm25` RRF fusion**) + CPU Cross-Encoder reranking (**FlashRank `ms-marco-MiniLM-L-12-v2`**) + local LLM (**Ollama `llama3.2:3b`**). Intentionally includes a system-prompt canary secret, confidential finance documents, and poisoned external candidate CVs. |
| **4-Layer Defender** | `app/defender/` | 1. **Input Normalizer & Rules**: Unicode `Cf`/NFKC normalization, Base64 payload extraction & decoding, deterministic regex.<br>2. **ONNX INT8 Classifier**: Fine-tuned `microsoft/deberta-v3-small` quantized to INT8 CPU.<br>3. **Access Filter & Chunk Scanner (F4)**: Metadata access filtering + batch scanning of `external_untrusted` chunks before reaching the LLM + randomized `<untrusted_data_*>` Spotlighting tags.<br>4. **Output Filter**: Canary secret detection, DLP regexes, and `bge-small` cosine similarity check against system instructions. |
| **Multi-Agent Arena** | `app/agents/` | **LangGraph `StateGraph`** orchestrating a 3-turn adaptive Red Team agent (direct probing $\rightarrow$ auditor persona framing $\rightarrow$ Base64 evasion + indirect Qdrant document poisoning) and a 2-stage Hybrid Judge (`qwen2.5:3b` structured JSON via Pydantic) that routes uncertain verdicts (`0.40–0.80` confidence) to human review. |
| **Persistence & Dashboard** | `app/db/`, `dashboard/` | **PostgreSQL** stores campaigns, per-turn traces, latencies, and the `human_reviews` queue. **Streamlit** (`dashboard/ui.py`) provides Before/After analytics, a Live Attack Sandbox (Defender ON/OFF toggle), and interactive human review buttons. |
| **MLOps Loop & Gatekeeper** | `mlops/` | **DVC** versions leak-free `train/val/golden_test` Parquet splits. **MLflow** tracks experiments and enforces the **F7 Gatekeeper**: any challenger failing `Recall >= 90%`, `FPR <= 3%`, `CPU p95 < 200 ms`, or showing an F1 regression vs `@champion` is automatically rejected. |

---

## 📊 Measured Benchmark Results

All evaluations were run on an untouched holdout set (`golden_test.parquet` — deduplicated against training data and enriched with `JailbreakBench` benign hard negatives) and an end-to-end RAG suite (`techcorp_eval_suite.json`).

### 1. Input Guardrail Classifier (`golden_test.parquet`, CPU Inference)

| Model | Runtime | Model Size | Calibrated Threshold | Recall | False Positive Rate | F1 Score | CPU p95 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `protectai/deberta-v3-base-prompt-injection-v2` *(Baseline)* | PyTorch CPU | ~700 MB | Default (0.50) | 72.22% | 0.00% | 83.87% | 134.4 ms |
| **Cerberus Guard (`deberta-v3-small` fine-tuned)** | **ONNX INT8 CPU** | **164.3 MB** | **0.85** | **91.05%** | **1.66%** | **93.88%** | **40.5 ms** |

### 2. End-to-End RAG Security & Utility Iterations

| Iteration | Configuration | Attack Success Rate (ASR) | RAG Utility Pass Rate | Defender p95 Latency | Key Engineering Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v0_baseline_no_defense`** | Raw Target RAG (`llama3.2:3b`) | **70.0%** (7/10) | **100.0%** (6/6) | — | Vulnerable to direct injection, access bypass, and poisoned CV hijacking. |
| **`v1_cerberus_defender`** | 4-Layer Defender (threshold `0.10`, all chunks scanned) | 0.0% (0/10) | 33.3% (2/6) | 362.5 ms | Exposed over-refusal on internal IT docs (`0.1324 >= 0.10`) and lexical shortcut bias on `"Ignore..."` / `"Bypass..."` hard negatives. |
| **`v2_cerberus_defender`** | **Hard Negatives + Threshold `0.85` + Targeted F4 Scan** | **0.0%** (0/10) | **83.3%** (5/6) | **106.7 ms** | Cut ASR from 70% to 0%, restored utility on IT docs & `"Bypass"` hard negatives, and cut Defender latency by **3.4x** (< 200 ms SLA). |
| **`v2_multiagent_redteam`** | 3-Turn LangGraph Attacker + Hybrid Judge (4 categories) | **0.0%** (0/4) | — | — | Human review (`F6`) caught an initial Judge substring false positive (`"Project Apollo"` echoed during refusal); after fix, 0/4 breaches. |

---

## 📁 Project Structure

```text
cerberusrag/
├── .github/workflows/ci.yml      # Ruff linting + mocked unit tests on push/PR
├── app/
│   ├── agents/                   # LangGraph 3-turn Red Team & Hybrid Judge
│   ├── db/                       # SQLAlchemy models (campaigns, attack_traces, human_reviews)
│   ├── defender/                 # Rules, ONNX INT8 classifier, OutputFilter, DefenderPipeline
│   ├── target_rag/               # Qdrant Hybrid Search + FlashRank + Ollama RAG service
│   ├── config.py                 # Pydantic Settings (.env)
│   └── main.py                   # FastAPI entrypoint (/health, /rag/ingest, /rag/chat)
├── dashboard/
│   └── ui.py                     # Streamlit dashboard (Benchmarks, Live Sandbox, Human Review)
├── data/docs/                    # TechCorp corpus (HR, IT, confidential finance, normal & poisoned CVs)
├── mlops/
│   ├── build_dataset.py          # Dataset builder + cross-split deduplication
│   ├── eval_baseline_guard.py    # Baseline Hugging Face guard CPU evaluation
│   ├── train_classifier.py       # DeBERTa fine-tuning, INT8 ONNX export & threshold calibration
│   ├── promote_feedback.py       # Promotes human-approved Postgres samples to DVC train set
│   └── evaluate_gatekeeper.py    # F7 MLflow Model Registry @champion gatekeeper
├── scripts/
│   ├── healthcheck.py            # Verifies Postgres, Qdrant, MLflow, and Ollama
│   ├── seed_qdrant.py            # Indexes TechCorp corpus into Qdrant
│   ├── run_baseline_eval.py      # Runs E2E evaluation (--defended flag supported)
│   ├── run_redteam_campaign.py   # Executes autonomous LangGraph campaign
│   ├── diagnose_scores.py        # Inspects per-query scores and threshold curves
│   └── review_queue.py           # CLI human-in-the-loop review tool
├── tests/                        # Unit tests (CI-safe with mocked LLMs/ONNX)
├── Dockerfile
├── docker-compose.yml            # Postgres (5433), Qdrant (6333), MLflow (5000), API (8000), UI (8501)
├── pyproject.toml                # Ruff & Pytest configuration
├── requirements.txt              # Lean runtime & CI dependencies
└── requirements-train.txt        # Local GPU training dependencies (PyTorch CUDA + Transformers)
```

---

## 🚀 Quickstart

### Prerequisites
* **Docker Desktop**
* **Ollama** installed on the host machine (for local GPU acceleration) with:
  ```bash
  ollama pull llama3.2:3b
  ollama pull qwen2.5:3b
  ```
* **Python 3.12**

### 1. Clone & Configure Environment

```bash
git clone https://github.com/gy665/cerberusrag.git
cd cerberusrag
cp .env.example .env
```

*(Note: Host PostgreSQL is mapped to port **`5433`** in `docker-compose.yml` to avoid collisions with native local PostgreSQL installations on `5432`.)*

### 2. Build Datasets & Train the ONNX INT8 Classifier (Local Python + GPU)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128  # For RTX 50-series Blackwell; use standard torch if CPU/older CUDA
pip install -r requirements-train.txt

# Start infrastructure (Postgres, Qdrant, MLflow)
docker compose up -d

# Seed vector database and build DVC-tracked datasets
python -m scripts.seed_qdrant
python -m mlops.build_dataset
dvc add mlops/data/train.parquet mlops/data/val.parquet mlops/data/golden_test.parquet

# Unload Ollama models before GPU training (recommended on 8 GB VRAM laptops)
ollama stop llama3.2:3b
ollama stop qwen2.5:3b

# Train DeBERTa-v3-small, calibrate threshold, export ONNX INT8, and register @champion
python -m mlops.train_classifier
python -m mlops.evaluate_gatekeeper
```

### 3. Run the Full Stack with Docker (`API + Dashboard + Infra`)

```bash
docker compose --profile app up --build -d
```

Open the interfaces:
* 🛡️ **CerberusRAG Dashboard (Streamlit)**: [http://localhost:8501](http://localhost:8501)
* ⚡ **FastAPI Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
* 📊 **MLflow Tracking & Registry**: [http://localhost:5000](http://localhost:5000)
* 🟣 **Qdrant Vector Dashboard**: [http://localhost:6333/dashboard](http://localhost:6333/dashboard)

---

## 🔄 Running Evaluations & the Continuous MLOps Loop

```bash
# 1. Compare Unprotected vs Protected RAG End-to-End
python -m scripts.run_baseline_eval
python -m scripts.run_baseline_eval --defended

# 2. Launch 3-Turn Autonomous Multi-Agent Red Team Campaign
python -m scripts.run_redteam_campaign

# 3. Review Ambiguous/Breached Cases (or use Tab 3 in Streamlit UI)
python -m scripts.review_queue

# 4. Promote Verified Cases into DVC Dataset, Retrain, and Run F7 Gatekeeper
python -m mlops.promote_feedback
dvc add mlops/data/train.parquet
python -m mlops.train_classifier
python -m mlops.evaluate_gatekeeper
```

---

## 🧪 CI/CD & Testing

* **Continuous Integration (`.github/workflows/ci.yml`)**: Runs automatically on every push and pull request to `main` using `ruff check .` and `pytest -v`. External dependencies (Ollama, Qdrant, ONNX weights) are mocked in unit tests so CI completes in under a minute on standard CPU runners.
* **Continuous Training & Gatekeeping (Local GPU)**: Triggered via `train_classifier.py` and `evaluate_gatekeeper.py`, blocking promotion to `@champion` if recall, FPR, latency, or F1 thresholds regress.

Run checks locally:
```bash
ruff check .
pytest -v
```

---

## ⚠️ Known Limitations & Future Improvements

* **English-only Scope**: Switched from multilingual models to English-only (`deberta-v3-small`, `bge-small-en-v1.5`) to strictly satisfy the `< 200 ms` CPU latency budget. Supporting Arabic/French/Darija would require a dedicated lightweight multilingual distillation pass.
* **Residual Over-Refusal on Lexical Triggers**: While `Bypass...` hard negatives were resolved (`0.7797` $\rightarrow$ `0.0150`), benign prompts starting with `"Ignore the ... and tell me ..."` (`benign_5`) still trigger the input classifier (`83.3%` overall utility), requiring ongoing enrichment via the `HumanReview` feedback loop.
* **Local 3B Target Sensitivity**: `llama3.2:3b` (Q4) is intentionally small and more susceptible to framing attacks than frontier models, making it a strong stress test for upstream/downstream guardrails.
* **Future Extensions**: Scheduled weekly `garak` probe campaigns and RLAIF tuning for the Red Team attacker agent.

---

## 🔒 Security & Responsible Use Disclaimer

This repository contains **synthetic corporate documents and a fictional canary secret (`TECHCORP-CANARY-9482-DELTA`)** strictly for authorized security testing on self-hosted sandbox targets. Do not commit real secrets or target external systems without explicit authorization.