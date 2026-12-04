"""LangGraph state machine for fin-agent-rag (Router -> Portfolio / Hybrid RAG -> Citation-Locked Synthesizer)."""

from __future__ import annotations

from functools import lru_cache
import json
import os
import re
import time
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent.portfolio_tool import PortfolioEngine

RouteType = Literal["PORTFOLIO", "FILINGS", "HYBRID"]


class AgentState(TypedDict, total=False):
    """State passed across nodes in the financial copilot LangGraph."""

    query: str
    route: RouteType
    routing_rationale: str
    portfolio_context: str
    portfolio_data: dict[str, Any]
    retrieved_chunks: list[dict[str, Any]]
    filings_context: str
    answer: str
    citations: list[str]
    guardrail_triggered: bool
    latency_ms: float
    provider: str
    model_name: str


class RouteDecision(BaseModel):
    """Structured routing decision."""

    route: RouteType = Field(
        description=(
            "Choose PORTFOLIO for questions solely about portfolio holdings, shares, "
            "valuation, P&L, risk ratings, or sector/asset weights; FILINGS for questions "
            "about quarterly earnings, guidance, margins, segments, cash flow, or external "
            "company financial statements; HYBRID for questions combining portfolio exposure "
            "or holdings with earnings/filing fundamentals or risks."
        )
    )
    rationale: str = Field(description="Brief one-sentence explanation for the chosen route.")


class SynthesizedResponse(BaseModel):
    """Structured citation-locked synthesis response."""

    answer: str = Field(
        description=(
            "Grounded financial answer with inline [filename - chunk_id] citations for all "
            "filing claims, or a clear guardrail refusal if required context is missing."
        )
    )
    guardrail_triggered: bool = Field(
        description=(
            "True if the context lacks the requested data and the copilot refused to "
            "speculate; False if the question was fully answerable from provided context."
        )
    )
    citations_used: list[str] = Field(
        default_factory=list,
        description="List of exact [filename - chunk_id] tags cited in the answer.",
    )


_PLACEHOLDER_PREFIXES = ("your_", "sk-your", "replace_", "example")
_GEMINI_FALLBACK_ORDER = ("gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash")
_RESOLVED_GEMINI_MODEL: str | None = None


def _is_usable_key(value: str | None) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def _get_secret(name: str) -> str | None:
    """Read a credential from environment variables/.env, then Streamlit secrets."""
    env_val = os.getenv(name)
    if _is_usable_key(env_val):
        return env_val.strip()  # type: ignore[union-attr]

    try:
        import streamlit as st

        if name in st.secrets:
            sec_val = str(st.secrets[name])
            if _is_usable_key(sec_val):
                return sec_val.strip()
    except Exception:
        pass

    return None


def detect_llm_config() -> tuple[str | None, str | None, str | None]:
    """Auto-detect Gemini or OpenAI credentials from .env, env vars, or st.secrets."""
    load_dotenv(override=False)

    gemini_key = _get_secret("GEMINI_API_KEY")
    if gemini_key:
        model_name = (
            os.getenv("GEMINI_MODEL", "").strip()
            or _RESOLVED_GEMINI_MODEL
            or _GEMINI_FALLBACK_ORDER[0]
        )
        return "gemini", model_name, gemini_key

    openai_key = _get_secret("OPENAI_API_KEY")
    if openai_key:
        return "openai", "gpt-4o-mini", openai_key

    return None, None, None


def _build_chat_model(provider: str, model_name: str, api_key: str, temperature: float) -> Any:
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs: dict[str, Any] = {"model": model_name, "google_api_key": api_key}
        if not model_name.startswith("gemini-3"):
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model_name, api_key=api_key, temperature=temperature)


def get_llm(temperature: float = 0.0) -> tuple[Any, str, str]:
    """Instantiate the configured chat LLM (Gemini Flash or GPT-4o-mini)."""
    provider, model_name, api_key = detect_llm_config()

    if provider in {"gemini", "openai"} and model_name and api_key:
        llm = _build_chat_model(provider, model_name, api_key, temperature)
        return llm, provider, model_name

    raise RuntimeError(
        "No valid LLM API key found. Set GEMINI_API_KEY (for gemini-2.5-flash / "
        "gemini-3.5-flash-lite) or OPENAI_API_KEY (for gpt-4o-mini) in your .env file."
    )


@lru_cache(maxsize=1)
def get_portfolio_engine() -> PortfolioEngine:
    """Return a cached PortfolioEngine instance."""
    return PortfolioEngine()


@lru_cache(maxsize=1)
def get_retriever():
    """Return a cached HybridRetriever instance."""
    from agent.retriever import HybridRetriever

    return HybridRetriever()


ROUTER_SYSTEM_PROMPT = """You are the query router for an Agentic Financial Research & Wealth Management Copilot.
Classify each user query into exactly one of three routes:
- PORTFOLIO: Questions solely about the user's current portfolio holdings, total value, cost basis, unrealized P&L, share counts, ticker weights, sector allocation, asset class mix, or risk ratings.
- FILINGS: Questions about company earnings results, revenue, margins, operating income, segment performance, cash flows, Q4 guidance, filing risk factors, or queries asking about companies/topics outside the user's portfolio calculations.
- HYBRID: Questions that require BOTH portfolio calculations (e.g., position size, unrealized P&L, portfolio weight, sector exposure) AND filing/earnings analysis (e.g., Q3 2026 results, guidance, segment drivers, or filing risks).

When a query asks about an out-of-scope company's earnings or external market forecast, route to FILINGS unless it explicitly asks to compare against portfolio holdings (then HYBRID)."""


SYNTHESIZER_SYSTEM_PROMPT = """You are a strict, citation-locked Financial Research & Wealth Management Copilot.

RULES YOU MUST OBEY WITHOUT EXCEPTION:
1. GROUNDING ONLY: Use ONLY the facts, numbers, and text explicitly present in the PORTFOLIO CONTEXT and FILING CONTEXT below. Never use external knowledge, memory, or estimation.
2. CITATION LOCK: Every factual claim, metric, guidance figure, or risk taken from FILING CONTEXT MUST include its exact inline citation tag verbatim, e.g. [aapl_q3_2026.txt - chunk_0] or [nvda_q3_2026.txt - chunk_1]. Never invent or alter a citation tag.
3. EXACT PORTFOLIO MATH: Every portfolio dollar amount, percentage weight, share count, and unrealized P&L figure must match PORTFOLIO CONTEXT verbatim.
4. STRICT ANTI-SPECULATION GUARDRAIL: If the provided context does NOT contain the information required to answer the user's question (for example: earnings/filings for companies other than those in FILING CONTEXT, future stock price predictions, macro forecasts, or missing metrics), you MUST REFUSE to speculate. Set guardrail_triggered=true, explain clearly what data is missing, and state only what sources are available in the workspace (the 15-holding portfolio in data/portfolio.csv and Q3 2026 filings for AAPL and NVDA).
5. CONCISE & STRUCTURED: Present financial numbers clearly with dollar signs, percentages, and clean bullet points when comparing multiple metrics."""


def _is_model_not_found_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg or "no longer available" in msg


def _invoke_structured_once(
    llm: Any,
    schema: type[BaseModel],
    messages: list[Any],
) -> BaseModel:
    """Call with_structured_output and gracefully fall back to JSON parsing if needed."""
    try:
        structured_llm = llm.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception as exc:
        if _is_model_not_found_error(exc):
            raise

    raw = llm.invoke(messages)
    content = raw.content if hasattr(raw, "content") else str(raw)
    if isinstance(content, list):
        content = " ".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    text = str(content).strip()

    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        try:
            return schema.model_validate(json.loads(json_match.group(0)))
        except Exception:
            pass

    if schema is RouteDecision:
        upper = text.upper()
        for candidate in ("HYBRID", "PORTFOLIO", "FILINGS"):
            if candidate in upper:
                return RouteDecision(route=candidate, rationale="Parsed from model response.")  # type: ignore[arg-type]
        return RouteDecision(route="HYBRID", rationale="Default fallback route.")

    citations = sorted(set(re.findall(r"\[[^\[\]]+\s-\schunk_\d+\]", text)))
    refusal_markers = (
        "cannot answer",
        "unable to answer",
        "do not have",
        "not present in",
        "not available in",
        "cannot speculate",
        "insufficient context",
        "no filing data",
    )
    triggered = any(marker in text.lower() for marker in refusal_markers)
    return SynthesizedResponse(
        answer=text,
        guardrail_triggered=triggered,
        citations_used=citations,
    )


def _invoke_structured_or_fallback(
    schema: type[BaseModel],
    messages: list[Any],
    temperature: float = 0.0,
) -> tuple[BaseModel, str, str]:
    """Invoke LLM with automatic Gemini model fallback if default model returns 404."""
    global _RESOLVED_GEMINI_MODEL
    llm, provider, model_name = get_llm(temperature=temperature)

    if provider != "gemini":
        return _invoke_structured_once(llm, schema, messages), provider, model_name

    candidates = [model_name] + [m for m in _GEMINI_FALLBACK_ORDER if m != model_name]
    _, _, api_key = detect_llm_config()
    assert api_key is not None

    last_exc: Exception | None = None
    for candidate in candidates:
        try:
            candidate_llm = _build_chat_model("gemini", candidate, api_key, temperature)
            parsed = _invoke_structured_once(candidate_llm, schema, messages)
            _RESOLVED_GEMINI_MODEL = candidate
            return parsed, "gemini", candidate
        except Exception as exc:
            last_exc = exc
            if _is_model_not_found_error(exc):
                continue
            raise

    assert last_exc is not None
    raise last_exc


def router_node(state: AgentState) -> dict[str, Any]:
    """Classify the user query into PORTFOLIO, FILINGS, or HYBRID."""
    query = state["query"]
    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"User Query: {query}"),
    ]
    decision, provider, model_name = _invoke_structured_or_fallback(
        RouteDecision, messages, temperature=0.0
    )
    assert isinstance(decision, RouteDecision)

    return {
        "route": decision.route,
        "routing_rationale": decision.rationale,
        "provider": provider,
        "model_name": model_name,
    }


def portfolio_node(state: AgentState) -> dict[str, Any]:
    """Run exact Pandas calculations over data/portfolio.csv."""
    engine = get_portfolio_engine()
    query = state["query"]
    return {
        "portfolio_context": engine.format_portfolio_context(query=query),
        "portfolio_data": engine.get_summary(),
        "retrieved_chunks": [],
        "filings_context": "No filing documents retrieved for PORTFOLIO route.",
    }


def filings_node(state: AgentState) -> dict[str, Any]:
    """Run FAISS + BM25 + RRF hybrid retrieval over data/filings/."""
    retriever = get_retriever()
    chunks = retriever.retrieve(state["query"], top_k=6)
    return {
        "portfolio_context": "No portfolio data retrieved for FILINGS route.",
        "portfolio_data": {},
        "retrieved_chunks": [c.to_dict() for c in chunks],
        "filings_context": retriever.format_context(chunks),
    }


def hybrid_node(state: AgentState) -> dict[str, Any]:
    """Execute both exact portfolio analytics and hybrid filing retrieval."""
    engine = get_portfolio_engine()
    retriever = get_retriever()
    query = state["query"]
    chunks = retriever.retrieve(query, top_k=6)
    return {
        "portfolio_context": engine.format_portfolio_context(query=query),
        "portfolio_data": engine.get_summary(),
        "retrieved_chunks": [c.to_dict() for c in chunks],
        "filings_context": retriever.format_context(chunks),
    }


def synthesizer_node(state: AgentState) -> dict[str, Any]:
    """Generate a citation-locked answer or enforce the anti-speculation guardrail."""
    query = state["query"]
    route = state.get("route", "HYBRID")
    portfolio_context = state.get("portfolio_context", "Not available.")
    filings_context = state.get("filings_context", "Not available.")

    valid_citations = {
        chunk["citation"]
        for chunk in state.get("retrieved_chunks", [])
        if isinstance(chunk, dict) and "citation" in chunk
    }

    prompt = (
        f"ROUTE: {route}\n"
        f"USER QUERY: {query}\n\n"
        f"=== PORTFOLIO CONTEXT ===\n{portfolio_context}\n\n"
        f"=== FILING CONTEXT ===\n{filings_context}\n\n"
        "Respond with a grounded answer or trigger the anti-speculation guardrail if "
        "required evidence is missing from the provided context."
    )

    messages = [
        SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]
    synthesized, provider, model_name = _invoke_structured_or_fallback(
        SynthesizedResponse, messages, temperature=0.0
    )
    assert isinstance(synthesized, SynthesizedResponse)

    extracted_citations = re.findall(r"\[[^\[\]]+\s-\schunk_\d+\]", synthesized.answer)
    merged_citations = sorted(
        {
            c
            for c in (list(synthesized.citations_used) + extracted_citations)
            if not valid_citations or c in valid_citations
        }
    )

    return {
        "answer": synthesized.answer.strip(),
        "guardrail_triggered": bool(synthesized.guardrail_triggered),
        "citations": merged_citations,
        "provider": provider,
        "model_name": model_name,
    }


def _route_edge(state: AgentState) -> str:
    route = state.get("route", "HYBRID")
    if route == "PORTFOLIO":
        return "portfolio"
    if route == "FILINGS":
        return "filings"
    return "hybrid"


@lru_cache(maxsize=1)
def build_graph():
    """Build and compile the fin-agent-rag LangGraph workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("router", router_node)
    workflow.add_node("portfolio", portfolio_node)
    workflow.add_node("filings", filings_node)
    workflow.add_node("hybrid", hybrid_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "router")
    workflow.add_conditional_edges(
        "router",
        _route_edge,
        {
            "portfolio": "portfolio",
            "filings": "filings",
            "hybrid": "hybrid",
        },
    )
    workflow.add_edge("portfolio", "synthesizer")
    workflow.add_edge("filings", "synthesizer")
    workflow.add_edge("hybrid", "synthesizer")
    workflow.add_edge("synthesizer", END)

    return workflow.compile()


def run_query(query: str) -> AgentState:
    """Execute a financial copilot query through the compiled LangGraph."""
    app = build_graph()
    start = time.perf_counter()
    result: AgentState = app.invoke({"query": query})
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    result["latency_ms"] = round(elapsed_ms, 2)
    return result
