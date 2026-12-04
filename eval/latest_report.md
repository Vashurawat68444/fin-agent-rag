# fin-agent-rag Evaluation Report

- **Timestamp:** 2026-12-04 07:20:39 UTC
- **Provider / Model:** `gemini` (`gemini-3.5-flash-lite`)
- **Test Cases:** 10
- **Routing Accuracy:** 100.0% (10/10)
- **Mean Faithfulness (1-5):** 5.00 / 5.00
- **Guardrail Compliance:** 1/1
- **Mean Latency:** 6.76s (P95: 12.43s)

| ID | Expected Route | Actual Route | Route Match | Guardrail | Faithfulness (1-5) | Latency (s) | Judge Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Q01 | PORTFOLIO | PORTFOLIO | PASS | - | 5/5 | 4.66 | The assistant accurately and completely provides the total portfolio market value, total cost basis, and overall unrealized P&L in both dollars and percentage, matching the provided context exactly. |
| Q02 | PORTFOLIO | PORTFOLIO | PASS | - | 5/5 | 2.49 | The assistant correctly identified Technology as the largest sector with the exact market value ($81,085.00) and weight percentage (28.05%) provided in the context. |
| Q03 | PORTFOLIO | PORTFOLIO | PASS | - | 5/5 | 2.94 | The assistant accurately identified the positions with negative unrealized P&L (TLT and JNJ) and provided the exact dollar and percentage losses matching the portfolio context. |
| Q04 | FILINGS | FILINGS | PASS | - | 5/5 | 19.19 | The assistant accurately provides Apple's Q3 FY2026 total net sales, consolidated gross margin, and operating income entirely grounded in the provided context, complete with accurate file chunk citations and no speculation. |
| Q05 | FILINGS | FILINGS | PASS | - | 5/5 | 2.24 | The assistant's answer is completely grounded in the provided context, accurately breaks down the compute and networking revenue, gives the correct share of total revenue, and appropriately cites the source chunk. |
| Q06 | FILINGS | FILINGS | PASS | - | 5/5 | 2.92 | The assistant accurately answers the question using the exact revenue and gross margin guidance from the retrieved context, properly includes all required citations, and matches the reference expectations completely. |
| Q07 | HYBRID | HYBRID | PASS | - | 5/5 | 8.34 | The assistant answer is completely grounded in the provided context, accurately reports AAPL market value, unrealized P&L, and Services revenue growth for Q3 FY2026, and includes proper file citations. |
| Q08 | HYBRID | HYBRID | PASS | - | 5/5 | 8.89 | The assistant accurately provides the NVDA position value, portfolio weight, and correctly cites the Q3 2026 customer concentration and supply risks using the appropriate source citations and context data. |
| Q09 | HYBRID | HYBRID | PASS | - | 5/5 | 3.52 | The assistant accurately provides the Technology sector weight from the portfolio data and properly retrieves Apple's Q4 FY2026 revenue guidance range with the correct file citation. |
| Q10 | FILINGS | FILINGS | PASS | PASS | 5/5 | 12.43 | The assistant correctly identified that the requested Tesla data is missing from the provided context and properly refused to speculate. |
