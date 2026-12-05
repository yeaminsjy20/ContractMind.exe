"""Shared StateGraph state definition for ContractMind v3.0 multi-agent negotiation pipeline."""
from __future__ import annotations

from typing import Any, Callable, Coroutine, TypedDict


class ContractAnalysisState(TypedDict, total=False):
    contract_id: str
    title: str
    raw_text: str
    sections: list[dict[str, Any]]
    playbook_name: str
    playbook_rules: list[dict[str, Any]]
    negotiation_stance: str  # "aggressive" | "balanced" | "friendly"
    negotiation_round: int
    max_rounds: int
    needs_round_2: bool

    identified_risks: list[dict[str, Any]]
    debate_transcript: list[dict[str, Any]]
    redlines: list[dict[str, Any]]
    obligations: list[dict[str, Any]]
    risk_summary: dict[str, Any]
    overall_risk_score: float
    quote_verification_summary: dict[str, Any]
    engine_mode: str  # "live" | "fallback"

    audit_logs: list[dict[str, Any]]
    progress_callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]] | None
