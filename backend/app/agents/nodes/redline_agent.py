"""Redline Synthesizer Agent: Posture-aware multi-round Arbiter with monotonic risk scoring & LEDGAR grounding."""
from __future__ import annotations

import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app.agents.llm_client import llm_gateway
from app.agents.state import ContractAnalysisState
from app.services.diff_engine import compute_word_diff
from app.services.rag_engine import rag_engine


SEVERITY_WEIGHTS: dict[str, float] = {
    "CRITICAL": 45.0,
    "HIGH": 25.0,
    "MEDIUM": 12.0,
    "LOW": 5.0,
}

STANCE_INSTRUCTIONS: dict[str, str] = {
    "aggressive": (
        "Adopt a Buyer-Aggressive posture: enforce strict 1x annual fee liability caps, zero AI data usage, "
        "minimum 45-day cure periods, and full vendor indemnification."
    ),
    "balanced": (
        "Adopt a Balanced Market posture: bilateral 12-month fee caps, 2x IP indemnity super-cap, "
        "30-day cure period, and zero AI training on confidential data."
    ),
    "friendly": (
        "Adopt a Fast-Close Friendly posture: minimize markup friction while eliminating existential traps "
        "(uncapped liability and unconsented AI model training) using standard commercial language."
    ),
}

STANCE_SUFFIX: dict[str, str] = {
    "aggressive": " Any deviation requires express written sign-off by Customer's General Counsel, and aggregate Customer liability shall never exceed six (6) months of fees paid.",
    "balanced": "",
    "friendly": " Both parties agree to collaborate in good faith to expedite operational execution under standard commercial terms.",
}


def compute_monotonic_risk_score(risks: list[dict[str, Any]]) -> float:
    """Monotonically increasing exponential-saturation risk score (0-100).

    Unlike a plain average, adding more risks always increases or sustains the composite score:
    - 0 risks -> 12.5 (baseline commercial review residual)
    - 1 MEDIUM -> ~8.2..20, 1 CRITICAL -> ~27..60, 2 CRITICAL + 2 HIGH -> ~63..85+
    """
    if not risks:
        return 12.5
    weighted_sum = sum(
        SEVERITY_WEIGHTS.get(str(r.get("severity", "MEDIUM")).upper(), 12.0)
        for r in risks
    )
    # Calibrated curve: 1 CRITICAL (45) -> ~47.5; 2 CRITICAL + 1 HIGH (115) -> ~79.5; 4+ severe -> ~90-98
    score = 100.0 * (1.0 - math.exp(-weighted_sum / 72.0))
    return round(min(99.5, max(12.5, score)), 1)


def _upsert_agent_audit_log(
    audit_logs: list[dict[str, Any]],
    agent_name: str,
    action: str,
    model_name: str,
    p_tok: int,
    c_tok: int,
    latency_ms: float,
    cost_usd: float,
) -> list[dict[str, Any]]:
    updated = [dict(x) for x in audit_logs]
    for entry in updated:
        if entry.get("agent_name") == agent_name:
            entry["action"] = action
            entry["model_name"] = model_name
            entry["prompt_tokens"] += p_tok
            entry["completion_tokens"] += c_tok
            entry["total_tokens"] += p_tok + c_tok
            entry["latency_ms"] = round(entry["latency_ms"] + latency_ms, 2)
            entry["estimated_cost_usd"] = round(entry["estimated_cost_usd"] + cost_usd, 8)
            return updated
    updated.append(
        {
            "agent_name": agent_name,
            "action": action,
            "model_name": model_name,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "latency_ms": latency_ms,
            "estimated_cost_usd": round(cost_usd, 8),
        }
    )
    return updated


async def redline_node(state: ContractAnalysisState) -> ContractAnalysisState:
    """Synthesize posture-aware consensus redlines grounded in authentic SEC EDGAR precedents."""
    t0 = time.time()
    cb = state.get("progress_callback")
    current_round = int(state.get("negotiation_round", 1))
    max_rounds = int(state.get("max_rounds", 2))
    stance = str(state.get("negotiation_stance", "balanced")).lower()
    stance_prompt = STANCE_INSTRUCTIONS.get(stance, STANCE_INSTRUCTIONS["balanced"])

    if cb:
        await cb(
            {
                "stage": "redline",
                "status": "running",
                "round": current_round,
                "message": (
                    f"Redline Synthesizer (Round {current_round} · {stance.title()} posture) "
                    "grounding edits in authentic SEC EDGAR LEDGAR precedents..."
                ),
            }
        )

    risks = state.get("identified_risks") or []
    debate_transcript = list(state.get("debate_transcript") or [])
    existing_redlines = [dict(rl) for rl in (state.get("redlines") or [])]
    ts = datetime.now(timezone.utc).isoformat()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0
    model_used = "contractmind-legal-sim"
    engine_mode = state.get("engine_mode", "fallback")

    if current_round >= 2 and existing_redlines:
        # Round 2: refine only CRITICAL redlines incorporating Opposing Counsel's Round 2 counter-offer
        risk_by_sec = {
            (str(r.get("section_number", "")), str(r.get("category", ""))): r
            for r in risks
        }
        redlines = existing_redlines
        refined_count = 0
        for rl in redlines:
            if str(rl.get("risk_severity", "")).upper() != "CRITICAL":
                continue
            refined_count += 1
            sec_num = str(rl.get("section_number", "1"))
            orig_text = str(rl.get("original_text", ""))
            prev_sugg = str(rl.get("suggested_text", ""))
            cat = str(rl.get("category", "Critical Risk"))
            matched_r = risk_by_sec.get((sec_num, cat), {})
            r2_rebuttal = str(matched_r.get("opposing_rebuttal", ""))

            round2_addendum = (
                " Notwithstanding the foregoing, Provider may retain strictly anonymized, aggregated operational "
                "security telemetry incapable of re-identifying Customer or reconstructing Confidential Information."
                if "ai" in cat.lower() or "data" in cat.lower()
                else " Both parties shall provide prompt written notice within fifteen (15) days of any claim and cooperate reasonably in mitigation."
            )
            fallback_r2 = (
                prev_sugg
                if round2_addendum.strip()[:40] in prev_sugg
                else f"{prev_sugg}{round2_addendum}"
            )

            llm_res = await llm_gateway.generate(
                prompt=(
                    f"Round 2 Final Arbitration for Section {sec_num} ({cat}).\n"
                    f"{stance_prompt}\n\n"
                    f"Round 1 Draft:\n{prev_sugg[:1200]}\n\n"
                    f"Opposing Counsel Round 2 Counter-Offer:\n{r2_rebuttal}\n\n"
                    "Refine the clause to lock in final bilateral consensus while preserving core enterprise protections. "
                    "Return ONLY the revised clause text (no markdown fences)."
                ),
                system_prompt="You are an impartial Senior Commercial Arbiter finalizing Round 2 consensus redlines.",
                fallback_text=fallback_r2,
            )
            new_sugg = llm_res.text.strip() or fallback_r2
            rl["suggested_text"] = new_sugg
            rl["diff_tokens"] = compute_word_diff(orig_text, new_sugg)
            rl["negotiation_rounds"] = current_round
            rl["opposing_rebuttal"] = r2_rebuttal or rl.get("opposing_rebuttal", "")
            rl["legal_rationale"] = (
                f"{rl.get('legal_rationale', '')} [Round 2 Consensus Reached]"
                if "[Round 2" not in str(rl.get("legal_rationale", ""))
                else rl.get("legal_rationale", "")
            )
            total_prompt_tokens += llm_res.prompt_tokens
            total_completion_tokens += llm_res.completion_tokens
            total_cost += llm_res.estimated_cost_usd
            model_used = llm_res.model
            if not llm_res.is_fallback:
                engine_mode = "live"

        overall_score = compute_monotonic_risk_score(risks)
        debate_transcript.append(
            {
                "agent": "Redline Synthesizer Agent",
                "role": "Consensus Arbiter (Round 2 Final)",
                "round": current_round,
                "section_number": "ALL",
                "category": "Round 2 Final Consensus",
                "argument": (
                    f"Finalized Round 2 compromise across {refined_count} critical clause(s) under {stance.title()} posture. "
                    "Incorporated counterparty telemetry/notice safeguards while keeping liability caps and zero-AI-training protections intact."
                ),
                "timestamp": ts,
            }
        )
        needs_round_2 = False
    else:
        # Round 1: draft redlines for all identified risks
        redlines = []
        for r in risks:
            sec_num = str(r.get("section_number", "1"))
            orig_text = str(r.get("matched_excerpt", "")).strip()
            fallback_sugg = str(r.get("consensus_replacement", "")).strip() or orig_text
            category = str(r.get("category", "Risk"))
            rationale = str(r.get("legal_rationale", ""))
            opposing_rebuttal = str(r.get("opposing_rebuttal", ""))

            # Query 2,000 authentic SEC EDGAR / LexGLUE LEDGAR precedents via BM25
            precedents = rag_engine.query_knowledge_base(
                f"{category} {rationale}", n_results=2
            )
            precedent_ctx = "\n".join(
                f"- [{p.get('category', 'LEDGAR')} | {p.get('id', 'edgar')}] {p.get('text', '')[:320]}"
                for p in precedents
            )

            # Preserve header line if present in original excerpt
            first_line = orig_text.splitlines()[0] if orig_text else ""
            if (
                first_line
                and any(
                    first_line.lower().startswith(p)
                    for p in ("section ", "article ", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.")
                )
                and not fallback_sugg.startswith(first_line)
            ):
                fallback_sugg = f"{first_line}\n{fallback_sugg}"

            suffix = STANCE_SUFFIX.get(stance, "")
            if suffix and suffix.strip()[:30] not in fallback_sugg:
                fallback_sugg = f"{fallback_sugg}{suffix}"

            llm_res = await llm_gateway.generate(
                prompt=(
                    f"Draft an execution-ready consensus replacement clause for Section {sec_num} "
                    f"resolving '{category}'.\n{stance_prompt}\n\n"
                    f"Original Clause:\n{orig_text[:1200]}\n\n"
                    f"Auditor Critique: {rationale}\n"
                    f"Opposing Counsel Position: {opposing_rebuttal}\n"
                    f"Authentic SEC EDGAR / LEDGAR Precedents:\n{precedent_ctx}\n\n"
                    "Return ONLY the revised clause text (preserve the section heading line if present, no markdown fences)."
                ),
                system_prompt="You are an impartial Senior Commercial Arbiter drafting enforceable redlines.",
                fallback_text=fallback_sugg,
            )

            suggested_text = llm_res.text.strip() or fallback_sugg
            total_prompt_tokens += llm_res.prompt_tokens
            total_completion_tokens += llm_res.completion_tokens
            total_cost += llm_res.estimated_cost_usd
            model_used = llm_res.model
            if not llm_res.is_fallback:
                engine_mode = "live"

            diff_tokens = compute_word_diff(orig_text, suggested_text)
            redline_id = f"rl_{uuid.uuid4().hex[:8]}"

            top_prec = precedents[0] if precedents else {}
            precedent_note = (
                f" Grounded in SEC EDGAR / LEDGAR filing precedent ({top_prec.get('category', 'Commercial')}, {top_prec.get('id', 'edgar')})."
                if top_prec
                else ""
            )

            redlines.append(
                {
                    "id": redline_id,
                    "section_number": sec_num,
                    "category": category,
                    "page_number": int(r.get("page_number", 1) or 1),
                    "quote_verified": bool(r.get("quote_verified", True)),
                    "quote_match_score": float(r.get("quote_match_score", 1.0)),
                    "original_text": orig_text,
                    "suggested_text": suggested_text,
                    "diff_type": "modification",
                    "risk_severity": str(r.get("severity", "MEDIUM")).upper(),
                    "legal_rationale": f"{rationale}{precedent_note}".strip(),
                    "opposing_rebuttal": opposing_rebuttal,
                    "precedent_id": top_prec.get("id", ""),
                    "precedent_category": top_prec.get("category", ""),
                    "precedent_excerpt": str(top_prec.get("text", ""))[:260],
                    "negotiation_stance": stance,
                    "negotiation_rounds": 1,
                    "diff_tokens": diff_tokens,
                    "accepted": None,
                    "custom_prompt": None,
                }
            )

        overall_score = compute_monotonic_risk_score(risks)
        has_critical = any(str(r.get("severity", "")).upper() == "CRITICAL" for r in risks)
        needs_round_2 = bool(has_critical and current_round < max_rounds)

        debate_transcript.append(
            {
                "agent": "Redline Synthesizer Agent",
                "role": "Consensus Arbiter (Round 1)",
                "round": 1,
                "section_number": "ALL",
                "category": "Consensus Synthesis",
                "argument": (
                    f"Synthesized {len(redlines)} consensus redline(s) ({stance.title()} posture) grounded in authentic SEC EDGAR / LEDGAR precedents. "
                    f"Monotonic Composite Contract Risk Score: {overall_score}/100."
                    + (
                        " Escalating CRITICAL provisions to Round 2 adversarial negotiation."
                        if needs_round_2
                        else " Consensus converged in Round 1."
                    )
                ),
                "timestamp": ts,
            }
        )

    elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    audit_logs = _upsert_agent_audit_log(
        audit_logs=list(state.get("audit_logs") or []),
        agent_name="Redline Synthesizer Agent",
        action=f"synthesize_consensus_redlines_r{current_round}",
        model_name=model_used,
        p_tok=total_prompt_tokens,
        c_tok=total_completion_tokens,
        latency_ms=elapsed_ms,
        cost_usd=total_cost,
    )

    next_round = current_round + 1 if needs_round_2 else current_round

    if cb:
        await cb(
            {
                "stage": "redline",
                "status": "completed",
                "round": current_round,
                "engine_mode": engine_mode,
                "message": (
                    f"Round {current_round} redlines drafted (Risk Score: {overall_score}/100)."
                    + (" Entering Round 2 negotiation for CRITICAL clauses..." if needs_round_2 else "")
                ),
            }
        )

    return {
        **state,
        "redlines": redlines,
        "overall_risk_score": overall_score,
        "negotiation_round": next_round,
        "needs_round_2": needs_round_2,
        "engine_mode": engine_mode,
        "debate_transcript": debate_transcript,
        "audit_logs": audit_logs,
    }
