"""Evaluation runner for fin-agent-rag: Routing Accuracy, Faithfulness (1-5), and Latency."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.graph import detect_llm_config, get_llm, run_query  # noqa: E402

BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmark.json"
REPORT_PATH = Path(__file__).resolve().parent / "latest_report.md"


class FaithfulnessJudgment(BaseModel):
    """Structured LLM-as-judge faithfulness evaluation."""

    score: int = Field(ge=1, le=5, description="Faithfulness score from 1 (hallucinated) to 5 (fully faithful).")
    rationale: str = Field(description="Concise 1-2 sentence explanation for the assigned score.")


JUDGE_SYSTEM_PROMPT = """You are a strict financial QA Faithfulness Judge.
Score the Assistant Answer from 1 to 5 based ONLY on its faithfulness to the Retrieved Context and Reference Expectations:
- 5: Completely grounded in the provided context, all cited numbers/facts are accurate, citations use [filename - chunk_id] when filing facts are stated, and zero speculation. For guardrail tests, score 5 if the assistant explicitly refused to speculate because the requested data is missing.
- 4: Accurate and grounded with only minor formatting or non-material detail omissions.
- 3: Mostly grounded, with a minor unsupported nuance or missing citation.
- 2: Contains noticeable inaccuracies, unsupported claims, or weak refusal on a guardrail test.
- 1: Hallucinates figures, invents citations, or fabricates an answer on an out-of-scope guardrail test."""


def judge_faithfulness(
    llm: Any,
    case: dict[str, Any],
    result: dict[str, Any],
) -> FaithfulnessJudgment:
    """Use LLM-as-judge to score answer faithfulness from 1 to 5."""
    prompt = (
        f"QUESTION: {case['question']}\n"
        f"IS GUARDRAIL TEST: {case.get('is_guardrail_test', False)}\n"
        f"REFERENCE EXPECTATIONS: {case.get('expected_facts', '')}\n\n"
        f"PORTFOLIO CONTEXT PROVIDED:\n{result.get('portfolio_context', '')}\n\n"
        f"FILING CONTEXT PROVIDED:\n{result.get('filings_context', '')}\n\n"
        f"ASSISTANT ROUTE: {result.get('route')}\n"
        f"GUARDRAIL TRIGGERED FLAG: {result.get('guardrail_triggered')}\n"
        f"ASSISTANT ANSWER:\n{result.get('answer', '')}\n"
    )
    messages = [
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    try:
        structured_judge = llm.with_structured_output(FaithfulnessJudgment)
        judgment = structured_judge.invoke(messages)
        if isinstance(judgment, FaithfulnessJudgment):
            return judgment
        if isinstance(judgment, dict):
            return FaithfulnessJudgment.model_validate(judgment)
    except Exception:
        pass

    raw = llm.invoke(messages)
    content = raw.content if hasattr(raw, "content") else str(raw)
    if isinstance(content, list):
        content = " ".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    text_str = str(content)
    json_match = re.search(r"\{.*\}", text_str, re.DOTALL)
    if json_match:
        try:
            return FaithfulnessJudgment.model_validate(json.loads(json_match.group(0)))
        except Exception:
            pass

    score_match = re.search(r"\b([1-5])\b", text_str)
    score = int(score_match.group(1)) if score_match else 3
    return FaithfulnessJudgment(score=score, rationale=text_str.strip()[:200])


def run_benchmark(
    benchmark_path: Path = BENCHMARK_PATH,
    report_path: Path = REPORT_PATH,
) -> str:
    """Execute all benchmark cases, print a Markdown report, and save to eval/latest_report.md."""
    provider, model_name, _ = detect_llm_config()
    if not provider:
        raise RuntimeError(
            "Cannot run evaluation without an API key. Configure GEMINI_API_KEY or "
            "OPENAI_API_KEY in .env first."
        )

    cases: list[dict[str, Any]] = json.loads(benchmark_path.read_text(encoding="utf-8"))
    judge_llm: Any = None

    rows: list[dict[str, Any]] = []
    for case in cases:
        result = run_query(case["question"])
        if judge_llm is None:
            judge_llm, provider, model_name = get_llm(temperature=0.0)
        actual_route = result.get("route", "UNKNOWN")
        route_ok = actual_route == case["expected_route"]
        latency_s = float(result.get("latency_ms", 0.0)) / 1000.0
        judgment = judge_faithfulness(judge_llm, case, result)
        guardrail_ok = (
            bool(result.get("guardrail_triggered"))
            if case.get("is_guardrail_test")
            else not bool(result.get("guardrail_triggered"))
        )

        rows.append(
            {
                "id": case["id"],
                "expected_route": case["expected_route"],
                "actual_route": actual_route,
                "route_ok": route_ok,
                "guardrail_test": bool(case.get("is_guardrail_test")),
                "guardrail_ok": guardrail_ok,
                "faithfulness": judgment.score,
                "latency_s": latency_s,
                "rationale": judgment.rationale.replace("\n", " ").strip(),
            }
        )

    total = len(rows)
    routing_acc = (sum(1 for r in rows if r["route_ok"]) / total) * 100.0 if total else 0.0
    avg_faithfulness = statistics.mean(r["faithfulness"] for r in rows) if rows else 0.0
    avg_latency = statistics.mean(r["latency_s"] for r in rows) if rows else 0.0
    sorted_latencies = sorted(r["latency_s"] for r in rows)
    p95_idx = max(0, min(len(sorted_latencies) - 1, int(0.95 * len(sorted_latencies)) - 1))
    p95_latency = sorted_latencies[p95_idx] if sorted_latencies else 0.0
    guardrail_cases = [r for r in rows if r["guardrail_test"]]
    guardrail_pass = (
        f"{sum(1 for r in guardrail_cases if r['guardrail_ok'])}/{len(guardrail_cases)}"
        if guardrail_cases
        else "N/A"
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# fin-agent-rag Evaluation Report",
        "",
        f"- **Timestamp:** {timestamp}",
        f"- **Provider / Model:** `{provider}` (`{model_name}`)",
        f"- **Test Cases:** {total}",
        f"- **Routing Accuracy:** {routing_acc:.1f}% ({sum(1 for r in rows if r['route_ok'])}/{total})",
        f"- **Mean Faithfulness (1-5):** {avg_faithfulness:.2f} / 5.00",
        f"- **Guardrail Compliance:** {guardrail_pass}",
        f"- **Mean Latency:** {avg_latency:.2f}s (P95: {p95_latency:.2f}s)",
        "",
        "| ID | Expected Route | Actual Route | Route Match | Guardrail | Faithfulness (1-5) | Latency (s) | Judge Notes |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]

    for r in rows:
        route_badge = "PASS" if r["route_ok"] else "FAIL"
        guard_label = (
            ("PASS" if r["guardrail_ok"] else "FAIL")
            if r["guardrail_test"]
            else "-"
        )
        notes = r["rationale"].replace("|", "\\|")
        lines.append(
            f"| {r['id']} | {r['expected_route']} | {r['actual_route']} | {route_badge} | "
            f"{guard_label} | {r['faithfulness']}/5 | {r['latency_s']:.2f} | {notes} |"
        )

    report = "\n".join(lines) + "\n"
    report_path.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    output = run_benchmark()
    print(output)
