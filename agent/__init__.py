"""fin-agent-rag agent package."""

from __future__ import annotations

from typing import Any

__all__ = ["PortfolioEngine", "HybridRetriever", "RetrievedChunk"]


def __getattr__(name: str) -> Any:
    if name == "PortfolioEngine":
        from agent.portfolio_tool import PortfolioEngine

        return PortfolioEngine
    if name in {"HybridRetriever", "RetrievedChunk"}:
        from agent.retriever import HybridRetriever, RetrievedChunk

        return HybridRetriever if name == "HybridRetriever" else RetrievedChunk
    raise AttributeError(f"module 'agent' has no attribute {name!r}")
