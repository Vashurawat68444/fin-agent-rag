"""Exact Pandas calculation engine for wealth portfolio analytics."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd

DEFAULT_PORTFOLIO_PATH = Path(__file__).resolve().parent.parent / "data" / "portfolio.csv"


class PortfolioEngine:
    """Computes exact portfolio valuations, unrealized P&L, and allocation weights."""

    REQUIRED_COLUMNS = {
        "Ticker",
        "Asset_Class",
        "Shares",
        "Avg_Cost",
        "Current_Price",
        "Sector",
        "Risk_Rating",
    }

    def __init__(self, csv_path: str | Path = DEFAULT_PORTFOLIO_PATH) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Portfolio CSV not found at {self.csv_path}")
        self._df = self._load_and_compute()

    def _load_and_compute(self) -> pd.DataFrame:
        df = pd.read_csv(self.csv_path)
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Portfolio CSV missing required columns: {sorted(missing)}")

        df = df.copy()
        df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
        df["Shares"] = pd.to_numeric(df["Shares"], errors="raise").astype(float)
        df["Avg_Cost"] = pd.to_numeric(df["Avg_Cost"], errors="raise").astype(float)
        df["Current_Price"] = pd.to_numeric(df["Current_Price"], errors="raise").astype(float)

        df["Cost_Basis"] = df["Shares"] * df["Avg_Cost"]
        df["Market_Value"] = df["Shares"] * df["Current_Price"]
        df["Unrealized_PnL"] = df["Market_Value"] - df["Cost_Basis"]
        df["Unrealized_PnL_Pct"] = (df["Unrealized_PnL"] / df["Cost_Basis"]) * 100.0

        total_value = float(df["Market_Value"].sum())
        df["Portfolio_Weight_Pct"] = (
            (df["Market_Value"] / total_value) * 100.0 if total_value > 0 else 0.0
        )

        return df.sort_values(by="Market_Value", ascending=False).reset_index(drop=True)

    @property
    def dataframe(self) -> pd.DataFrame:
        """Return a copy of the computed portfolio holdings DataFrame."""
        return self._df.copy()

    def _aggregate_group(self, group_col: str) -> list[dict[str, Any]]:
        total_value = float(self._df["Market_Value"].sum())
        grouped = (
            self._df.groupby(group_col, as_index=False)
            .agg(
                Market_Value=("Market_Value", "sum"),
                Cost_Basis=("Cost_Basis", "sum"),
                Unrealized_PnL=("Unrealized_PnL", "sum"),
                Holdings_Count=("Ticker", "count"),
            )
            .sort_values(by="Market_Value", ascending=False)
            .reset_index(drop=True)
        )
        grouped["Unrealized_PnL_Pct"] = (
            grouped["Unrealized_PnL"] / grouped["Cost_Basis"]
        ) * 100.0
        grouped["Weight_Pct"] = (
            (grouped["Market_Value"] / total_value) * 100.0 if total_value > 0 else 0.0
        )

        records: list[dict[str, Any]] = []
        for row in grouped.to_dict(orient="records"):
            records.append(
                {
                    group_col: row[group_col],
                    "Market_Value": round(float(row["Market_Value"]), 2),
                    "Cost_Basis": round(float(row["Cost_Basis"]), 2),
                    "Unrealized_PnL": round(float(row["Unrealized_PnL"]), 2),
                    "Unrealized_PnL_Pct": round(float(row["Unrealized_PnL_Pct"]), 2),
                    "Weight_Pct": round(float(row["Weight_Pct"]), 2),
                    "Holdings_Count": int(row["Holdings_Count"]),
                }
            )
        return records

    def get_holdings(self) -> list[dict[str, Any]]:
        """Return ticker-level metrics for all portfolio holdings."""
        records: list[dict[str, Any]] = []
        for row in self._df.to_dict(orient="records"):
            records.append(
                {
                    "Ticker": str(row["Ticker"]),
                    "Asset_Class": str(row["Asset_Class"]),
                    "Sector": str(row["Sector"]),
                    "Risk_Rating": str(row["Risk_Rating"]),
                    "Shares": int(row["Shares"])
                    if float(row["Shares"]).is_integer()
                    else round(float(row["Shares"]), 4),
                    "Avg_Cost": round(float(row["Avg_Cost"]), 2),
                    "Current_Price": round(float(row["Current_Price"]), 2),
                    "Cost_Basis": round(float(row["Cost_Basis"]), 2),
                    "Market_Value": round(float(row["Market_Value"]), 2),
                    "Unrealized_PnL": round(float(row["Unrealized_PnL"]), 2),
                    "Unrealized_PnL_Pct": round(float(row["Unrealized_PnL_Pct"]), 2),
                    "Portfolio_Weight_Pct": round(float(row["Portfolio_Weight_Pct"]), 2),
                }
            )
        return records

    def get_ticker_metrics(self, tickers: list[str]) -> list[dict[str, Any]]:
        """Return computed metrics for specific ticker symbols."""
        normalized = {t.strip().upper() for t in tickers if t.strip()}
        return [h for h in self.get_holdings() if h["Ticker"] in normalized]

    def get_summary(self) -> dict[str, Any]:
        """Return exact portfolio-level KPIs, sector weights, and ticker metrics."""
        total_value = float(self._df["Market_Value"].sum())
        total_cost = float(self._df["Cost_Basis"].sum())
        total_pnl = float(self._df["Unrealized_PnL"].sum())
        total_pnl_pct = (total_pnl / total_cost) * 100.0 if total_cost > 0 else 0.0

        holdings = self.get_holdings()
        sector_weights = self._aggregate_group("Sector")
        asset_class_weights = self._aggregate_group("Asset_Class")
        risk_breakdown = self._aggregate_group("Risk_Rating")

        top_holding = holdings[0] if holdings else None
        top_sector = sector_weights[0] if sector_weights else None
        top_gainer = max(holdings, key=lambda h: h["Unrealized_PnL"]) if holdings else None
        worst_performer = min(holdings, key=lambda h: h["Unrealized_PnL"]) if holdings else None

        return {
            "total_value": round(total_value, 2),
            "total_cost_basis": round(total_cost, 2),
            "total_unrealized_pnl": round(total_pnl, 2),
            "total_unrealized_pnl_pct": round(total_pnl_pct, 2),
            "num_holdings": len(holdings),
            "top_holding": top_holding,
            "top_sector": top_sector,
            "top_gainer": top_gainer,
            "worst_performer": worst_performer,
            "sector_weights": sector_weights,
            "asset_class_weights": asset_class_weights,
            "risk_breakdown": risk_breakdown,
            "holdings": holdings,
        }

    def detect_mentioned_tickers(self, query: str) -> list[str]:
        """Identify any portfolio tickers explicitly mentioned in a user query."""
        tokens = set(re.findall(r"\b[A-Za-z]{1,6}\b", query.upper()))
        known_tickers = set(self._df["Ticker"].tolist())
        return sorted(tokens.intersection(known_tickers))

    def format_portfolio_context(self, query: str = "") -> str:
        """Format exact Pandas calculations into structured text for LLM synthesis."""
        summary = self.get_summary()
        lines = [
            "=== PORTFOLIO SUMMARY (Exact Pandas Calculations from data/portfolio.csv) ===",
            f"Total Portfolio Market Value: ${summary['total_value']:,.2f}",
            f"Total Cost Basis: ${summary['total_cost_basis']:,.2f}",
            (
                f"Total Unrealized P&L: ${summary['total_unrealized_pnl']:+,.2f} "
                f"({summary['total_unrealized_pnl_pct']:+.2f}%)"
            ),
            f"Total Holdings Count: {summary['num_holdings']}",
        ]

        if summary["top_holding"]:
            th = summary["top_holding"]
            lines.append(
                f"Largest Position: {th['Ticker']} (${th['Market_Value']:,.2f}, "
                f"{th['Portfolio_Weight_Pct']:.2f}% of portfolio)"
            )
        if summary["top_gainer"]:
            tg = summary["top_gainer"]
            lines.append(
                f"Top Dollar Gainer: {tg['Ticker']} (${tg['Unrealized_PnL']:+,.2f}, "
                f"{tg['Unrealized_PnL_Pct']:+.2f}%)"
            )
        if summary["worst_performer"]:
            wp = summary["worst_performer"]
            lines.append(
                f"Weakest Dollar Performer: {wp['Ticker']} (${wp['Unrealized_PnL']:+,.2f}, "
                f"{wp['Unrealized_PnL_Pct']:+.2f}%)"
            )

        lines.append("\n--- SECTOR WEIGHTS ---")
        for sec in summary["sector_weights"]:
            lines.append(
                f"- {sec['Sector']}: Market Value ${sec['Market_Value']:,.2f} | "
                f"Weight {sec['Weight_Pct']:.2f}% | "
                f"Unrealized P&L ${sec['Unrealized_PnL']:+,.2f} ({sec['Unrealized_PnL_Pct']:+.2f}%) | "
                f"Holdings: {sec['Holdings_Count']}"
            )

        lines.append("\n--- ASSET CLASS BREAKDOWN ---")
        for ac in summary["asset_class_weights"]:
            lines.append(
                f"- {ac['Asset_Class']}: Market Value ${ac['Market_Value']:,.2f} | "
                f"Weight {ac['Weight_Pct']:.2f}% | "
                f"Unrealized P&L ${ac['Unrealized_PnL']:+,.2f} ({ac['Unrealized_PnL_Pct']:+.2f}%)"
            )

        lines.append("\n--- RISK RATING BREAKDOWN ---")
        for rk in summary["risk_breakdown"]:
            lines.append(
                f"- {rk['Risk_Rating']} Risk: Market Value ${rk['Market_Value']:,.2f} | "
                f"Weight {rk['Weight_Pct']:.2f}% | Holdings: {rk['Holdings_Count']}"
            )

        lines.append("\n--- TICKER-LEVEL METRICS ---")
        for h in summary["holdings"]:
            lines.append(
                f"- {h['Ticker']} ({h['Asset_Class']} | {h['Sector']} | Risk: {h['Risk_Rating']}): "
                f"Shares={h['Shares']}, Avg_Cost=${h['Avg_Cost']:,.2f}, "
                f"Current_Price=${h['Current_Price']:,.2f}, Cost_Basis=${h['Cost_Basis']:,.2f}, "
                f"Market_Value=${h['Market_Value']:,.2f}, "
                f"Unrealized_PnL=${h['Unrealized_PnL']:+,.2f} ({h['Unrealized_PnL_Pct']:+.2f}%), "
                f"Portfolio_Weight={h['Portfolio_Weight_Pct']:.2f}%"
            )

        mentioned = self.detect_mentioned_tickers(query) if query else []
        if mentioned:
            lines.append("\n--- QUERY-MATCHED HOLDINGS ---")
            for h in self.get_ticker_metrics(mentioned):
                lines.append(
                    f"* {h['Ticker']}: {h['Shares']} shares @ ${h['Current_Price']:,.2f} = "
                    f"${h['Market_Value']:,.2f} ({h['Portfolio_Weight_Pct']:.2f}% weight), "
                    f"Unrealized P&L ${h['Unrealized_PnL']:+,.2f} ({h['Unrealized_PnL_Pct']:+.2f}%)"
                )

        return "\n".join(lines)
