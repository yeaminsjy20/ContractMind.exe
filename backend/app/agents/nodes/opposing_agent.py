"""Opposing Counsel Agent: Multi-round counterparty negotiator with live LLM rebuttals."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from app.agents.llm_client import llm_gateway
from app.agents.state import ContractAnalysisState


OPPOSING_DEFENSES: dict[str, str] = {
    "Uncapped Indemnification": (
        "Counterparty requires broad indemnification coverage for customer-supplied content and unauthorized integrations to keep base subscription pricing competitive without raising risk premiums."
    ),
    "Consequential Damages Waiver Missing": (
        "Certain direct operational losses and regulatory exposure from misuse cannot be arbitrarily waived where vendor bears asymmetric platform uptime commitments."
    ),
    "AI Model Training on Proprietary Data": (
        "Aggregated telemetry and de-identified interaction patterns enable latency tuning and automated anomaly detection that directly benefit enterprise accuracy."
    ),
    "Auto-Renewal Without Notice Trap": (
        "Standard multi-year renewal schedules preserve locked-in volume discount tiers and guarantee dedicated cloud capacity provisioning."
    ),
    "Immediate Termination Without Cure Window": (
        "Immediate suspension and termination rights are necessary strictly to prevent ongoing security compromises, payment default, or statutory violations."
    ),
    "Unlimited Audit Rights": (
        "Broad audit inspection rights reflect standard regulatory oversight expectations across regulated financial and healthcare deployments."
    ),
    "Asymmetric Attorney Fee Shifting": (
        "Fee recovery protects the service provider against uncollected invoices and frivolous collection disputes."
    ),
    "Non-Compete / Exclusivity Overbreadth": (
        "Exclusivity and non-compete protections safeguard substantial bespoke R&D and co-investment commitments made for this transaction."
    ),
    "Broad Data Exfiltration / Subprocessor Shield": (
        "Global cloud infrastructure relies on elastic multi-region subprocessors and automated failover; requiring individual pre-approvals degrades SLA availability."
    ),
    "Liquidated Damages Penalty Trap": (
        "Committed term pricing amortizes upfront onboarding engineering; early termination recovery reflects committed infrastructure reservations."
    ),
}

STANCE_GUIDANCE = {
    "aggressive": "Counterparty sees strict buyer redlines and pushes back firmly on commercial concessions.",
    "balanced": "Counterparty defends core margin levers while signaling readiness for market-standard bilateral caps.",
    "friendly": "Counterparty prioritizes fast deal closure and accepts streamlined mutual compromises.",
}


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
    """Aggregate multi-round telemetry into one canonical AuditLog row per agent."""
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


async def opposing_node(state: ContractAnalysisState) -> ContractAnalysisState:
    """Formulate Round 1 commercial counter-positions or Round 2 targeted counter-redline rebuttals."""
    t0 = time.time()
    cb = state.get("progress_callback")
    current_round = int(state.get("negotiation_round", 1))
    stance = str(state.get("negotiation_stance", "balanced")).lower()
    risks = state.get("identified_risks") or []
    existing_redlines = state.get("redlines") or []
    debate_transcript = list(state.get("debate_transcript") or [])
    ts = datetime.now(timezone.utc).isoformat()

    target_risks = (
        [r for r in risks if str(r.get("severity", "")).upper() == "CRITICAL"]
        if current_round >= 2
        else risks
    )

    if cb:
        await cb(
            {
                "stage": "opposing",
                "status": "running",
                "round": current_round,
                "message": (
                    f"Opposing Counsel Agent (Round {current_round}) challenging "
                    f"{len(target_risks)} {'critical redline(s)' if current_round >= 2 else 'flagged clause(s)'}..."
                ),
            }
        )

    risk_lines = "\n".join(
        f"- Section {r['section_number']} ({r['severity']}): {r['category']} — {str(r.get('matched_excerpt', ''))[:260]}"
        for r in target_risks
    ) or "No major risks raised."

    if current_round >= 2:
        round1_diffs = "\n".join(
            f"- Section {rl.get('section_number')}: Proposed '{str(rl.get('suggested_text', ''))[:240]}'"
            for rl in existing_redlines
            if str(rl.get("risk_severity", "")).upper() == "CRITICAL"
        )
        fallback_rebuttal = (
            f"Round 2 Counter-Offer: Opposing Counsel reviewed the Round 1 draft redlines on {len(target_risks)} "
            "critical clause(s). We can accept a mutual liability super-cap and strict zero-AI-training covenant "
            "provided anonymized operational security telemetry and a 15-day notice cure mechanism are preserved."
        )
        llm_prompt = (
            f"You are Opposing Counsel in Round 2 negotiation for '{state.get('title', 'Contract')}'.\n"
            f"Negotiation Context: {STANCE_GUIDANCE.get(stance, STANCE_GUIDANCE['balanced'])}\n"
            f"Round 1 Buyer Redlines:\n{round1_diffs}\n\n"
            "Return STRICT JSON: {\"opening\": \"2-sentence Round 2 counter-position\", "
            "\"clause_rebuttals\": [{\"section_number\": \"...\", \"rebuttal\": \"specific pragmatic fallback demand\"}]}"
        )
    else:
        fallback_rebuttal = (
            f"Opposing Counsel acknowledges the {len(risks)} objection(s) raised by Auditor Agent. "
            f"{STANCE_GUIDANCE.get(stance, STANCE_GUIDANCE['balanced'])} "
            "We are prepared to accept balanced mutual caps and structured notice mechanisms provided commercial fee certainty and SLA operational flexibility remain intact."
        )
        llm_prompt = (
            f"You are Opposing Counsel negotiating '{state.get('title', 'Contract')}'.\n"
            f"Negotiation Context: {STANCE_GUIDANCE.get(stance, STANCE_GUIDANCE['balanced'])}\n"
            f"Auditor objected to:\n{risk_lines}\n\n"
            "Return STRICT JSON: {\"opening\": \"2-3 sentence commercial counter-position\", "
            "\"clause_rebuttals\": [{\"section_number\": \"...\", \"rebuttal\": \"1-2 sentence clause-specific commercial defense\"}]}"
        )

    fallback_obj = {"opening": fallback_rebuttal, "clause_rebuttals": []}
    parsed, llm_res = await llm_gateway.generate_json(
        prompt=llm_prompt,
        system_prompt="You are sharp, pragmatic Counterparty Commercial Legal Counsel.",
        fallback_obj=fallback_obj,
    )

    opening_text = (
        str(parsed.get("opening", "")).strip()
        if isinstance(parsed, dict) and parsed.get("opening")
        else fallback_rebuttal
    )
    llm_rebuttal_map: dict[str, str] = {}
    if isinstance(parsed, dict) and isinstance(parsed.get("clause_rebuttals"), list):
        for item in parsed["clause_rebuttals"]:
            if isinstance(item, dict) and item.get("section_number") and item.get("rebuttal"):
                llm_rebuttal_map[str(item["section_number"]).strip()] = str(item["rebuttal"]).strip()

    debate_transcript.append(
        {
            "agent": "Opposing Counsel Agent",
            "role": f"Counterparty Negotiator (Round {current_round})",
            "round": current_round,
            "section_number": "ALL",
            "category": (
                "Round 2 Final Counter-Offer" if current_round >= 2 else "Commercial Counter-Position"
            ),
            "argument": opening_text,
            "timestamp": ts,
        }
    )

    # Attach latest rebuttal directly to risk objects so Redline Synthesizer & Word Comments can cite it
    updated_risks = [dict(r) for r in risks]
    for r in updated_risks:
        if current_round >= 2 and str(r.get("severity", "")).upper() != "CRITICAL":
            continue
        sec_num = str(r["section_number"])
        cat = r["category"]
        if sec_num in llm_rebuttal_map:
            rebuttal_text = llm_rebuttal_map[sec_num]
        elif current_round >= 2:
            rebuttal_text = (
                f"Round 2 Fallback on Section {sec_num} ({cat}): Counterparty agrees in principle to cap exposure "
                "and restrict proprietary data training, conditioned on retaining anonymized security telemetry and reciprocal notice windows."
            )
        else:
            defense = OPPOSING_DEFENSES.get(
                cat,
                "Standard commercial draft reflects market-rate pricing, volume discounts, and operational efficiency.",
            )
            rebuttal_text = (
                f"Rebuttal on Section {sec_num} ({cat}): {defense} "
                "Counterparty will compromise only if mutual procedural safeguards are preserved."
            )

        r["opposing_rebuttal"] = rebuttal_text
        debate_transcript.append(
            {
                "agent": "Opposing Counsel Agent",
                "role": f"Counterparty Negotiator (Round {current_round})",
                "round": current_round,
                "section_number": sec_num,
                "category": cat,
                "argument": rebuttal_text,
                "timestamp": ts,
            }
        )

    elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    audit_logs = _upsert_agent_audit_log(
        audit_logs=list(state.get("audit_logs") or []),
        agent_name="Opposing Counsel Agent",
        action=f"counterparty_rebuttal_r{current_round}",
        model_name=llm_res.model,
        p_tok=llm_res.prompt_tokens,
        c_tok=llm_res.completion_tokens,
        latency_ms=max(elapsed_ms, llm_res.latency_ms),
        cost_usd=llm_res.estimated_cost_usd,
    )

    engine_mode = state.get("engine_mode", "fallback")
    if not llm_res.is_fallback:
        engine_mode = "live"

    if cb:
        await cb(
            {
                "stage": "opposing",
                "status": "completed",
                "round": current_round,
                "engine_mode": engine_mode,
                "message": f"Opposing Counsel Round {current_round} counter-arguments logged.",
            }
        )

    return {
        **state,
        "identified_risks": updated_risks,
        "debate_transcript": debate_transcript,
        "engine_mode": engine_mode,
        "audit_logs": audit_logs,
    }
