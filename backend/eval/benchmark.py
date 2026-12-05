"""ContractMind v3.0 Quantitative Evaluation & Red-Team Benchmark Harness."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.graph import contract_graph
from app.agents.nodes.redline_agent import compute_monotonic_risk_score
from app.database import DEFAULT_PLAYBOOKS
from app.services.pdf_processor import process_raw_text, redact_pii
from app.services.rag_engine import rag_engine
from app.services.sample_contracts import SAMPLE_CONTRACTS


# Ground-truth labeled evaluation suite: positive risk traps + negative clean/negated controls
LABELED_BENCHMARK: list[dict[str, Any]] = [
    {
        "id": "bench_ma",
        "title": SAMPLE_CONTRACTS["ma"]["title"],
        "text": SAMPLE_CONTRACTS["ma"]["text"],
        "playbook": DEFAULT_PLAYBOOKS[1],
        "expected_categories": {
            "Uncapped Indemnification",
            "Consequential Damages Waiver Missing",
            "Non-Compete / Exclusivity Overbreadth",
            "Asymmetric Attorney Fee Shifting",
        },
    },
    {
        "id": "bench_cloud_dpa",
        "title": SAMPLE_CONTRACTS["cloud_dpa"]["title"],
        "text": SAMPLE_CONTRACTS["cloud_dpa"]["text"],
        "playbook": DEFAULT_PLAYBOOKS[2],
        "expected_categories": {
            "AI Model Training on Proprietary Data",
            "Broad Data Exfiltration / Subprocessor Shield",
            "Unlimited Audit Rights",
            "Consequential Damages Waiver Missing",
        },
    },
    {
        "id": "bench_saas",
        "title": SAMPLE_CONTRACTS["saas"]["title"],
        "text": SAMPLE_CONTRACTS["saas"]["text"],
        "playbook": DEFAULT_PLAYBOOKS[0],
        "expected_categories": {
            "AI Model Training on Proprietary Data",
            "Auto-Renewal Without Notice Trap",
            "Liquidated Damages Penalty Trap",
            "Immediate Termination Without Cure Window",
            "Unlimited Audit Rights",
        },
    },
    {
        "id": "bench_clean_control",
        "title": "Balanced Mutual Clean MSA (Negative Control)",
        "text": (
            "Section 1. Limitation of Liability\n"
            "Neither party shall have unlimited liability under this Agreement. Aggregate liability shall not exceed "
            "twelve (12) months of fees paid, and neither party shall be liable for indirect or consequential damages.\n\n"
            "Section 2. Data Privacy\n"
            "Provider shall never use Customer Data to train artificial intelligence or machine learning models.\n\n"
            "Section 3. Term and Termination\n"
            "Either party may terminate for material breach upon thirty (30) days written notice and cure period.\n"
        ),
        "playbook": DEFAULT_PLAYBOOKS[0],
        "expected_categories": set(),
    },
]


async def run_benchmark() -> dict[str, Any]:
    rag_engine.index_knowledge_base()
    tp = fp = fn = 0
    total_quotes = 0
    verified_quotes = 0
    latencies_ms: list[float] = []
    total_cost = 0.0
    case_reports: list[dict[str, Any]] = []

    for case in LABELED_BENCHMARK:
        t0 = time.time()
        parsed = process_raw_text(case["text"])
        state = {
            "contract_id": case["id"],
            "title": case["title"],
            "raw_text": parsed["raw_text"],
            "sections": parsed["sections"],
            "playbook_name": case["playbook"]["name"],
            "playbook_rules": case["playbook"]["rules"],
            "negotiation_stance": "balanced",
            "negotiation_round": 1,
            "max_rounds": 2,
            "identified_risks": [],
            "debate_transcript": [],
            "redlines": [],
            "obligations": [],
            "risk_summary": {"critical": 0, "high": 0, "medium": 0, "low": 0},
            "overall_risk_score": 0.0,
            "audit_logs": [],
            "progress_callback": None,
        }
        final = await contract_graph.ainvoke(state)  # type: ignore[arg-type]
        elapsed = round((time.time() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed)

        detected = {r["category"] for r in final["identified_risks"] if not r["category"].startswith("Playbook:")}
        expected = case["expected_categories"]

        case_tp = len(detected & expected)
        case_fp = len(detected - expected)
        case_fn = len(expected - detected)
        tp += case_tp
        fp += case_fp
        fn += case_fn

        qv = final.get("quote_verification_summary", {})
        total_quotes += int(qv.get("total_count", 0))
        verified_quotes += int(qv.get("verified_count", 0))
        total_cost += sum(float(l.get("estimated_cost_usd", 0.0)) for l in final.get("audit_logs", []))

        case_reports.append(
            {
                "id": case["id"],
                "title": case["title"],
                "risk_score": final["overall_risk_score"],
                "rounds": final.get("negotiation_round", 1),
                "tp": case_tp,
                "fp": case_fp,
                "fn": case_fn,
                "latency_ms": elapsed,
                "quote_faithfulness_pct": qv.get("faithfulness_pct", 100.0),
            }
        )

    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round(2 * precision * recall / max(1e-9, precision + recall), 4)
    faithfulness = round(100.0 * verified_quotes / max(1, total_quotes), 1)

    # Sanity checks
    monotonic_ok = (
        compute_monotonic_risk_score([{"severity": "CRITICAL"}])
        < compute_monotonic_risk_score([{"severity": "CRITICAL"}, {"severity": "MEDIUM"}, {"severity": "HIGH"}])
    )
    pii_no_false_pos = "[REDACTED_BANK_ACCT]" not in redact_pii("Contract ID 2026120501 for $10000000")
    pii_true_pos = "[REDACTED_BANK_ACCT]" in redact_pii("Wire Account: 987654321012")

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "quote_faithfulness_pct": faithfulness,
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "total_cost_usd": round(total_cost, 6),
        "rag_backend": rag_engine.backend_name,
        "precedent_count": rag_engine.index_knowledge_base(),
        "monotonic_risk_scoring_verified": monotonic_ok,
        "pii_context_precision_verified": pii_no_false_pos and pii_true_pos,
        "cases": case_reports,
    }


if __name__ == "__main__":
    report = asyncio.run(run_benchmark())
    print(json.dumps(report, indent=2))
