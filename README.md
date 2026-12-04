# fin-agent-rag — Agentic Financial Research & Wealth Management Copilot

`fin-agent-rag` is a modular, citation-locked financial research and wealth management copilot built with **LangGraph**, **Pandas**, **FAISS + BM25 Hybrid RAG (Reciprocal Rank Fusion)**, and **Streamlit**. It routes user queries across exact portfolio analytics, Q3 2026 earnings filings, or hybrid synthesis while enforcing strict anti-speculation guardrails.

## Architecture

```mermaid
flowchart TD
    U["User Query (Streamlit UI / Eval CLI)"] --> R["LangGraph Router (gemini-2.5-flash / gpt-4o-mini)"]
    R -->|PORTFOLIO| P["Portfolio Engine (Pandas over data/portfolio.csv)"]
    R -->|FILINGS| F["Hybrid RAG Retriever (FAISS + BM25 + RRF over data/filings/)"]
    R -->|HYBRID| H["Hybrid Fan-Out (Portfolio Engine + Hybrid RAG)"]
    P --> S["Citation-Locked Synthesizer & Anti-Speculation Guardrail"]
    F --> S
    H --> S
    S -->|Grounded Metrics + Citations| OUT["Answer + Route Badge + Latency + Evidence Drawer"]
    S -->|Missing Context| GR["Guardrail Refusal (No Speculation)"]
```

## Repository Structure

```text
fin_agent_rag/
├── agent/
│   ├── __init__.py
│   ├── graph.py              # LangGraph Router -> Portfolio / Hybrid RAG -> Synthesizer
│   ├── portfolio_tool.py     # Exact Pandas valuation, unrealized P&L & sector weights
│   └── retriever.py          # FAISS (all-MiniLM-L6-v2) + BM25Okapi via RRF
├── data/
│   ├── portfolio.csv         # 15-holding multi-asset wealth portfolio
│   └── filings/
│       ├── aapl_q3_2026.txt  # Apple Q3 FY2026 earnings & Q4 guidance summary
│       └── nvda_q3_2026.txt  # NVIDIA Q3 2026 earnings & Q4 guidance summary
├── eval/
│   ├── __init__.py
│   ├── benchmark.json        # 10 financial Q&A cases (incl. 1 guardrail refusal test)
│   └── run_eval.py           # Routing Accuracy, Faithfulness (1-5) & Latency runner
├── app.py                    # Streamlit copilot UI
├── requirements.txt
├── .env.example
└── README.md
```

## Setup & Quickstart

1. **Create and activate a virtual environment** (Python 3.10–3.12 recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure LLM credentials**:
   ```bash
   cp .env.example .env
   ```
   Set either `GEMINI_API_KEY` (uses `gemini-2.5-flash`) or `OPENAI_API_KEY` (uses `gpt-4o-mini`) in `.env`. If both are present, `GEMINI_API_KEY` takes precedence.

4. **Launch the Streamlit Copilot**:
   ```bash
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud (via GitHub)

1. **Push this repository to GitHub** (`.gitignore` already excludes `.env`, `.venv/`, and `.streamlit/secrets.toml` so your keys are never committed):
   ```bash
   git init
   git add .
   git commit -m "Initial fin-agent-rag MVP"
   git branch -M main
   git remote add origin https://github.com/<your-username>/fin-agent-rag.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io/), click **Create app**, select your `fin-agent-rag` repo, branch `main`, and main file `app.py`.
3. Under **Advanced settings -> Secrets** (or **App settings -> Secrets** after deploy), paste your API key:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
   *(Or `OPENAI_API_KEY = "your_openai_api_key_here"`.)* `agent/graph.py` automatically reads credentials from either `.env` (local) or `st.secrets` (Streamlit Cloud).

## Evaluation Metrics

The benchmark suite in `eval/benchmark.json` contains **10 financial Q&A test cases**:
- **3 `PORTFOLIO` queries** testing exact Pandas valuation, sector weights, and unrealized P&L calculations.
- **3 `FILINGS` queries** testing hybrid retrieval and `[filename - chunk_id]` citation fidelity on AAPL and NVDA Q3 2026 filings.
- **3 `HYBRID` queries** combining live portfolio exposure with earnings performance and disclosed risks.
- **1 Out-of-Scope Guardrail query** (`Q10`) verifying that the copilot refuses to speculate when asked about companies absent from `data/portfolio.csv` and `data/filings/`.

Run the full evaluation pipeline:
```bash
python eval/run_eval.py
```

### Tracked Metrics
| Metric | Definition |
| :--- | :--- |
| **Routing Accuracy (%)** | Exact match rate between the LangGraph Router decision (`PORTFOLIO`, `FILINGS`, `HYBRID`) and `expected_route`. |
| **Faithfulness (1–5)** | LLM-as-judge score verifying strict grounding in retrieved context, exact numerical fidelity, valid `[filename - chunk_id]` citations, and guardrail refusal behavior. |
| **Guardrail Compliance** | Pass/fail verification that out-of-scope queries trigger `guardrail_triggered = true` without fabricating numbers. |
| **Latency (s)** | End-to-end graph execution time (mean and P95) printed in stdout and persisted to `eval/latest_report.md`. |
