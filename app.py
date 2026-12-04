"""Clean Streamlit UI for fin-agent-rag (Agentic Financial Research & Wealth Management Copilot)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from agent.graph import detect_llm_config, get_portfolio_engine, get_retriever, run_query

st.set_page_config(
    page_title="fin-agent-rag | Wealth & research copilot",
    page_icon=":material/trending_up:",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_QUESTIONS = [
    ("PORTFOLIO", "What is my total portfolio value, unrealized P&L, and top 3 sector weights?"),
    ("FILINGS", "What were Apple's Q3 FY2026 revenue, gross margin, operating income, and Q4 guidance?"),
    ("FILINGS", "Break down NVIDIA's Q3 2026 Data Center compute vs. networking revenue and Q4 outlook."),
    ("HYBRID", "What is my NVDA position value and unrealized P&L, and what risks did NVDA flag in Q3 2026?"),
    ("HYBRID", "How much Technology exposure do I hold, and how did AAPL Services perform in Q3 2026?"),
    ("GUARDRAIL", "What was Tesla's Q3 2026 Cybertruck gross margin and 2027 stock price target?"),
]

ROUTE_BADGE_COLORS = {
    "PORTFOLIO": "green",
    "FILINGS": "blue",
    "HYBRID": "violet",
}

_LIGHT_MODE_CSS = """
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
[data-testid="stBottom"],
[data-testid="stBottom"] > div {
    background-color: #ffffff !important;
    color: #0f172a !important;
    color-scheme: light !important;
}

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: #f8fafc !important;
    color: #0f172a !important;
    border-right: 1px solid #e2e8f0;
    color-scheme: light !important;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] {
    color: #0f172a !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #475569 !important;
}

[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border-color: #cbd5e1 !important;
}

[data-testid="stExpander"],
[data-testid="stExpander"] details {
    background-color: #ffffff !important;
    border-color: #cbd5e1 !important;
    color: #0f172a !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #0f172a !important;
}

[data-testid="stChatMessage"] {
    background-color: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    color: #0f172a !important;
}

[data-testid="stBaseButton-secondary"],
.stButton > button {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border-color: #cbd5e1 !important;
}

[data-testid="stBaseButton-secondary"]:hover,
.stButton > button:hover {
    background-color: #f1f5f9 !important;
    border-color: #0f766e !important;
    color: #0f766e !important;
}

[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] textarea {
    background-color: #f8fafc !important;
    color: #0f172a !important;
    border-color: #cbd5e1 !important;
}

[data-testid="stCode"],
[data-testid="stCode"] pre,
pre,
:not(pre) > code {
    background-color: #f1f5f9 !important;
    color: #0f172a !important;
    border-color: #e2e8f0 !important;
}

[data-testid="stAlert"] p {
    color: #0f172a !important;
}

label[data-baseweb="checkbox"]:has(input[aria-checked="false"]) > div:first-child {
    background-color: #cbd5e1 !important;
    border: 1px solid #94a3b8 !important;
}

hr {
    border-color: #e2e8f0 !important;
}
</style>
"""

_LIGHT_CHART_INVERT_CSS = """
<style>
[data-testid="stVegaLiteChart"],
[data-testid="stDataFrame"] {
    filter: invert(1) hue-rotate(180deg);
}
</style>
"""


def _apply_theme_css(dark_mode: bool) -> None:
    """Apply Light mode CSS overrides when the sidebar toggle is switched off."""
    if dark_mode:
        return
    st.html(_LIGHT_MODE_CSS)
    base_theme_type = getattr(getattr(st.context, "theme", None), "type", None)
    if base_theme_type != "light":
        st.html(_LIGHT_CHART_INVERT_CSS)


@st.cache_resource
def _cached_portfolio_engine():
    return get_portfolio_engine()


@st.cache_resource
def _cached_retriever():
    return get_retriever()


def _render_badges(meta: dict[str, Any]) -> None:
    route = str(meta.get("route", "HYBRID"))
    badge_color = ROUTE_BADGE_COLORS.get(route, "gray")
    latency_ms = float(meta.get("latency_ms", 0.0))
    model_name = str(meta.get("model_name", "N/A"))
    guardrail = bool(meta.get("guardrail_triggered", False))

    parts = [
        f":{badge_color}-badge[:material/alt_route: Route: {route}]",
        f":gray-badge[:material/timer: {latency_ms / 1000.0:.2f}s ({latency_ms:.0f} ms)]",
        f":gray-badge[:material/smart_toy: {model_name}]",
    ]
    if guardrail:
        parts.append(":red-badge[:material/shield: Guardrail triggered]")

    st.markdown(" ".join(parts))


def _render_evidence(meta: dict[str, Any]) -> None:
    chunks = meta.get("retrieved_chunks") or []
    citations = meta.get("citations") or []
    portfolio_data = meta.get("portfolio_data") or {}
    rationale = meta.get("routing_rationale", "")

    evidence_exp = st.expander("Retrieved evidence & citations", expanded=False)
    with evidence_exp:
        if rationale:
            st.caption(f"Router rationale: {rationale}")

        if citations:
            st.markdown("**Citations used:** " + " ".join(f"`{c}`" for c in citations))

        if chunks:
            st.markdown("#### Hybrid RAG filing chunks (FAISS + BM25 via RRF)")
            for idx, chunk in enumerate(chunks, start=1):
                st.markdown(
                    f"**{idx}. `{chunk.get('citation', '')}`** — "
                    f"RRF: `{chunk.get('rrf_score')}` | "
                    f"FAISS rank: `{chunk.get('faiss_rank')}` (sim `{chunk.get('faiss_score')}`) | "
                    f"BM25 rank: `{chunk.get('bm25_rank')}` (score `{chunk.get('bm25_score')}`)"
                )
                st.code(chunk.get("text", ""), language="text")

        if portfolio_data and portfolio_data.get("sector_weights"):
            st.markdown("#### Exact portfolio snapshot (Pandas)")
            sec_df = pd.DataFrame(portfolio_data["sector_weights"])
            st.dataframe(
                sec_df,
                hide_index=True,
                alt="Portfolio sector weights and unrealized profit and loss snapshot",
            )

        if not chunks and not portfolio_data:
            st.info("No external evidence objects attached to this turn.")


def _render_sidebar() -> str | None:
    selected_question: str | None = None
    engine = _cached_portfolio_engine()
    summary = engine.get_summary()

    with st.sidebar:
        st.toggle(
            "Dark mode",
            key="dark_mode",
            help="Toggle between dark and light appearance (native switcher also in ⋮ → Settings).",
        )
        st.header("Portfolio KPIs", divider="gray")
        provider, model_name, _ = detect_llm_config()
        if provider and model_name:
            st.success(f"`{model_name}` ({provider})", icon=":material/check_circle:")
        else:
            st.warning(
                "Add `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` or Streamlit Secrets.",
                icon=":material/key:",
            )

        col1, col2 = st.columns(2)
        col1.metric("Total value", f"${summary['total_value']:,.2f}", border=True, height="stretch")
        col2.metric(
            "Unrealized P&L",
            f"${summary['total_unrealized_pnl']:+,.2f}",
            f"{summary['total_unrealized_pnl_pct']:+.2f}%",
            border=True,
            height="stretch",
        )

        col3, col4 = st.columns(2)
        col3.metric("Cost basis", f"${summary['total_cost_basis']:,.2f}", border=True, height="stretch")
        col4.metric("Holdings", f"{summary['num_holdings']} assets", border=True, height="stretch")

        if summary["top_sector"]:
            st.caption(
                f"**Top sector:** {summary['top_sector']['Sector']} "
                f"({summary['top_sector']['Weight_Pct']:.2f}%)"
            )
        if summary["top_holding"]:
            st.caption(
                f"**Largest position:** {summary['top_holding']['Ticker']} "
                f"(${summary['top_holding']['Market_Value']:,.2f})"
            )

        st.divider()
        st.subheader("Sector allocation (%)")
        sec_df = pd.DataFrame(summary["sector_weights"])[["Sector", "Weight_Pct"]]
        st.bar_chart(
            sec_df.set_index("Sector"),
            height=210,
            alt="Portfolio sector allocation weights in percent, led by Technology",
        )

        st.divider()
        st.subheader("Sample questions")
        for idx, (tag, question) in enumerate(SAMPLE_QUESTIONS):
            if st.button(f"[{tag}] {question}", key=f"sample_{idx}", width="stretch"):
                selected_question = question

        if st.button(
            "Clear chat history",
            icon=":material/delete_sweep:",
            width="stretch",
        ):
            st.session_state.messages = []
            st.rerun()

    return selected_question


def main() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("dark_mode", True)

    sidebar_prompt = _render_sidebar()
    _apply_theme_css(bool(st.session_state.dark_mode))

    st.title("fin-agent-rag: Financial research & wealth copilot")
    st.caption(
        "LangGraph router (`PORTFOLIO` / `FILINGS` / `HYBRID`) • "
        "Pandas portfolio engine • FAISS + BM25 RRF hybrid RAG • Citation-locked guardrails"
    )

    holdings_exp = st.expander(
        "View live 15-holding portfolio table (`data/portfolio.csv`)",
        expanded=False,
        on_change="rerun",
    )
    if holdings_exp.open:
        with holdings_exp:
            holdings_df = pd.DataFrame(_cached_portfolio_engine().get_holdings())
            st.dataframe(
                holdings_df,
                hide_index=True,
                alt="15-holding wealth portfolio with shares, cost basis, market value, and unrealized P&L",
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_badges(msg["meta"])
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_evidence(msg["meta"])

    user_prompt = st.chat_input(
        "Ask about portfolio P&L, sector weights, or AAPL/NVDA Q3 2026 filings..."
    )
    active_prompt = sidebar_prompt or user_prompt

    if active_prompt:
        st.session_state.messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Routing query, calculating metrics & retrieving filing citations..."):
                try:
                    # Warm cached retriever on first filing/hybrid query.
                    _cached_retriever()
                    result = run_query(active_prompt)
                    answer = result.get("answer", "")
                    meta = {
                        "route": result.get("route"),
                        "routing_rationale": result.get("routing_rationale"),
                        "latency_ms": result.get("latency_ms", 0.0),
                        "model_name": result.get("model_name", "N/A"),
                        "guardrail_triggered": result.get("guardrail_triggered", False),
                        "citations": result.get("citations", []),
                        "retrieved_chunks": result.get("retrieved_chunks", []),
                        "portfolio_data": result.get("portfolio_data", {}),
                    }
                    _render_badges(meta)
                    st.markdown(answer)
                    _render_evidence(meta)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "meta": meta}
                    )
                except Exception as exc:
                    error_msg = f"Execution error: {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg, "meta": None}
                    )


if __name__ == "__main__":
    main()
