"""Auditor Agent: Hybrid LLM + Playbook + Regex compliance defender with deterministic Quote Verification."""
from __future__ import annotations

import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app.agents.llm_client import llm_gateway
from app.agents.state import ContractAnalysisState
from app.services.playbook_engine import _is_term_violated


RISK_RULES: list[dict[str, Any]] = [
    {
        "category": "Uncapped Indemnification",
        "severity": "CRITICAL",
        "score": 90,
        "pattern": re.compile(
            r"(?:indemnif(?:y|ication)|hold\s+harmless).{0,220}?(?:without\s+limitation|unlimited|uncapped|all\s+claims\s+whatsoever|regardless\s+of\s+cap)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Clause imposes uncapped or unlimited indemnification liability without a negotiated monetary ceiling or fault nexus, exposing the balance sheet to existential loss."
        ),
        "suggested_mitigation": (
            "Cap third-party indemnification obligations at two times (2x) annual contract fees, conditioned upon prompt written notice, reasonable cooperation, and sole defense control."
        ),
        "consensus_replacement": (
            "Each party shall defend, indemnify, and hold harmless the other party from third-party intellectual property infringement or bodily injury claims directly caused by the indemnifying party's gross negligence or willful misconduct, subject to an aggregate liability super-cap equal to two times (2x) the total fees paid under this Agreement in the preceding twelve (12) months, conditioned on prompt written notice and sole control of defense."
        ),
    },
    {
        "category": "Consequential Damages Waiver Missing",
        "severity": "HIGH",
        "score": 75,
        "pattern": re.compile(
            r"(?:consequential|indirect|special|punitive|incidental)\s+damages.{0,180}?(?:shall\s+be\s+recoverable|not\s+excluded|excluded\s+solely\s+for\s+(?:vendor|provider)|only\s+vendor\s+shall\s+not)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Agreement fails to establish a mutual waiver of indirect, consequential, or lost-profit damages, or shields only the counterparty."
        ),
        "suggested_mitigation": (
            "Insert a bilateral waiver excluding indirect, incidental, consequential, and punitive damages for both parties."
        ),
        "consensus_replacement": (
            "NEITHER PARTY SHALL BE LIABLE TO THE OTHER FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL, EXEMPLARY, OR PUNITIVE DAMAGES, OR FOR ANY LOSS OF PROFITS, REVENUE, OR DATA, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES, AND AGGREGATE DIRECT LIABILITY SHALL NOT EXCEED TWELVE (12) MONTHS OF FEES PAID."
        ),
    },
    {
        "category": "AI Model Training on Proprietary Data",
        "severity": "CRITICAL",
        "score": 95,
        "pattern": re.compile(
            r"(?:train|training|fine-tun(?:e|ing)|improv(?:e|ing))(?:\s+(?:and|or)\s+(?:train|training|improv(?:e|ing)|fine-tun(?:e|ing)))?\s+(?:our\s+|its\s+|generalized\s+)?(?:artificial\s+intelligence|ai|machine\s+learning|llm|foundation)(?:\s+(?:and|or)\s+(?:artificial\s+intelligence|ai|machine\s+learning|llm|foundation))?\s+models|(?:perpetual|irrevocable|royalty-free)\s+license\s+to\s+(?:use|reproduce|train).{0,100}?(?:customer\s+data|inputs|prompts|content)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Counterparty claims a broad right to use proprietary Customer Data, prompts, or confidential inputs to train external AI/ML models, risking IP leakage and trade secret loss."
        ),
        "suggested_mitigation": (
            "Explicitly prohibit using Customer Data, prompts, or outputs to train, fine-tune, or evaluate any generalized or third-party AI/ML models."
        ),
        "consensus_replacement": (
            "Customer retains all right, title, and interest in and to Customer Data, prompts, and outputs. Provider is strictly prohibited from using, retaining, or processing Customer Data or Confidential Information to train, fine-tune, validate, or improve any generalized or third-party artificial intelligence or machine learning models."
        ),
    },
    {
        "category": "Auto-Renewal Without Notice Trap",
        "severity": "MEDIUM",
        "score": 55,
        "pattern": re.compile(
            r"(?:auto-?renew|automatically\s+renew).{0,180}?(?:without\s+(?:prior\s+)?notice|unless\s+terminated\s+(?:90|120)\s+days|successive\s+(?:three|3|two|2)-?year)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Evergreen automatic renewal locks the enterprise into multi-year commitments without mandatory advance vendor notice or reasonable opt-out window."
        ),
        "suggested_mitigation": (
            "Require 60-day advance written renewal reminder from Vendor and reduce Customer non-renewal notice window to 30 days."
        ),
        "consensus_replacement": (
            "Following the Initial Term, this Agreement may renew for successive one (1) year periods only if Provider delivers a written renewal reminder at least sixty (60) days prior to expiration and Customer does not provide written notice of non-renewal at least thirty (30) days prior to the renewal date."
        ),
    },
    {
        "category": "Immediate Termination Without Cure Window",
        "severity": "HIGH",
        "score": 70,
        "pattern": re.compile(
            r"terminat(?:e|ion).{0,160}?(?:immediately\s+without\s+(?:prior\s+)?(?:notice|cure)|without\s+(?:any\s+)?cure\s+(?:period|window)|at\s+its\s+sole\s+discretion\s+without\s+notice)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Grants counterparty unilateral right to terminate mission-critical services immediately without notice or opportunity to remediate alleged breaches."
        ),
        "suggested_mitigation": (
            "Mandate written notice detailing the alleged breach and a thirty (30) calendar day cure window before termination takes effect."
        ),
        "consensus_replacement": (
            "Either party may terminate this Agreement for material breach only if the breaching party fails to cure such breach within thirty (30) calendar days after receiving detailed written notice specifying the nature of the breach, with pro-rata refund of prepaid unearned fees upon termination for Provider breach."
        ),
    },
    {
        "category": "Unlimited Audit Rights",
        "severity": "MEDIUM",
        "score": 50,
        "pattern": re.compile(
            r"audit.{0,180}?(?:at\s+any\s+time|unlimited\s+audit|without\s+prior\s+notice|sole\s+expense\s+of\s+(?:customer|company)|unrestricted\s+access)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Permits invasive, unscheduled, unlimited on-site inspections at the company's sole cost, disrupting operations and exposing unrelated systems."
        ),
        "suggested_mitigation": (
            "Restrict audits to once per 12 months with 30 days prior written notice during business hours, satisfiable via SOC 2 Type II report."
        ),
        "consensus_replacement": (
            "Each party may conduct a compliance audit no more than once per twelve (12) months upon thirty (30) days advance written notice during normal business hours at the auditing party's expense; provided that delivery of an independent SOC 2 Type II or ISO 27001 attestation shall satisfy routine audit requirements."
        ),
    },
    {
        "category": "Asymmetric Attorney Fee Shifting",
        "severity": "MEDIUM",
        "score": 45,
        "pattern": re.compile(
            r"(?:attorneys['\u2019]?\s+fees|legal\s+fees).{0,160}?(?:solely\s+by\s+(?:customer|buyer|licensee)|only\s+(?:vendor|provider|seller)\s+shall\s+recover|shall\s+reimburse\s+(?:provider|vendor|seller)\s+regardless)|only\s+(?:seller|customer|buyer)\s+shall\s+reimburse.{0,120}?(?:attorneys['\u2019]?\s+fees|legal\s+fees|legal\s+costs)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "One-sided fee-shifting clause obligates only one party to pay all legal and collection costs even if the counterparty does not prevail."
        ),
        "suggested_mitigation": (
            "Convert to bilateral prevailing-party attorney fee recovery or each party bears its own legal expenses."
        ),
        "consensus_replacement": (
            "In any formal action or proceeding to enforce rights under this Agreement, the substantially prevailing party as determined by final non-appealable judgment shall be entitled to recover its reasonable outside attorneys' fees and court costs."
        ),
    },
    {
        "category": "Non-Compete / Exclusivity Overbreadth",
        "severity": "HIGH",
        "score": 80,
        "pattern": re.compile(
            r"(?:non-?compet(?:e|ition)|exclusiv(?:e|ity)).{0,180}?(?:perpetual|worldwide|any\s+(?:software|technology|business)\s+whatsoever|(?:five|5|ten|10)\s+years|prohibited\s+from\s+engaging\s+any\s+other)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Overbroad exclusivity or multi-year worldwide non-compete restricts core business operations and risks antitrust or enforceability invalidation."
        ),
        "suggested_mitigation": (
            "Narrow restrictive covenant to directly competing commercial lines for a maximum duration of twenty-four (24) months within agreed territories."
        ),
        "consensus_replacement": (
            "Any non-competition or exclusivity restriction hereunder shall apply solely to directly competing product offerings within the defined commercial vertical for a period not to exceed twenty-four (24) months from Closing, and shall not restrict independent internal development or existing passive investments."
        ),
    },
    {
        "category": "Broad Data Exfiltration / Subprocessor Shield",
        "severity": "HIGH",
        "score": 75,
        "pattern": re.compile(
            r"(?:subprocessor|third-party\s+processor|transfer\s+personal\s+data).{0,180}?(?:without\s+(?:prior\s+)?notice|no\s+liability\s+for\s+subprocessor|shielded\s+from\s+liability|any\s+jurisdiction\s+without\s+safeguards)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Permits onboarding arbitrary subprocessors and cross-border data transfers without prior notice, objection rights, or flow-down liability."
        ),
        "suggested_mitigation": (
            "Mandate 30-day advance written notice of new subprocessors, Customer objection rights, Standard Contractual Clauses, and full Processor flow-down liability."
        ),
        "consensus_replacement": (
            "Processor shall not engage any new subprocessor or transfer Personal Data cross-border without thirty (30) days prior written notice to Customer, an opportunity for Customer to object on reasonable data-protection grounds, execution of Standard Contractual Clauses, and Processor's full primary liability for all subprocessor acts and omissions."
        ),
    },
    {
        "category": "Liquidated Damages Penalty Trap",
        "severity": "HIGH",
        "score": 70,
        "pattern": re.compile(
            r"(?:liquidated\s+damages|early\s+termination\s+fee|penalty\s+multiplier).{0,180}?(?:100%\s+of\s+remaining|three\s+times|3x|10x|punitive|immediately\s+accelerated)",
            re.IGNORECASE | re.DOTALL,
        ),
        "legal_rationale": (
            "Imposes punitive liquidated damages or full contract acceleration penalties disproportionate to actual administrative harm."
        ),
        "suggested_mitigation": (
            "Replace punitive fee acceleration with proportionate service credits or capped documented direct transition costs."
        ),
        "consensus_replacement": (
            "In no event shall either party be subject to punitive liquidated damages or full fee acceleration upon termination for cause; any termination settlement or SLA remedy shall be limited to documented direct transition wind-down expenses or proportionate service credits capped at fifteen percent (15%) of monthly recurring fees."
        ),
    },
]

SEVERITY_SCORES = {"CRITICAL": 92, "HIGH": 75, "MEDIUM": 52, "LOW": 28}


def _normalize_ws(text: str) -> str:
    return " ".join((text or "").lower().split())


def verify_quote_against_section(quote: str, section_text: str) -> tuple[bool, float]:
    """Deterministic anti-hallucination guardrail verifying cited quote exists in source section."""
    q_norm = _normalize_ws(quote)
    s_norm = _normalize_ws(section_text)
    if not q_norm or not s_norm:
        return False, 0.0
    if q_norm in s_norm:
        return True, 1.0
    # Token overlap check for slightly paraphrased or truncated quotes
    q_tokens = set(re.findall(r"[a-z0-9]+", q_norm))
    s_tokens = set(re.findall(r"[a-z0-9]+", s_norm))
    if not q_tokens:
        return False, 0.0
    overlap = len(q_tokens & s_tokens) / len(q_tokens)
    return overlap >= 0.80, round(overlap, 3)


def _scan_playbook_violations(
    sections: list[dict[str, Any]],
    playbook_rules: list[dict[str, Any]],
    existing_keys: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Actively enforce corporate playbook rules on each section using negation-aware checks."""
    findings: list[dict[str, Any]] = []
    for sec in sections:
        sec_num = str(sec.get("section_number", "1"))
        sec_title = str(sec.get("title", "Clause"))
        sec_text = str(sec.get("text", ""))
        sec_lower = sec_text.lower()
        page_num = int(sec.get("page_number", 1) or 1)
        if not sec_lower.strip():
            continue

        for pb_rule in playbook_rules:
            cat = str(pb_rule.get("category", "Playbook Policy Violation")).strip()
            terms = [str(t).lower().strip() for t in (pb_rule.get("unacceptable_terms") or []) if t]
            matched_terms = [t for t in terms if _is_term_violated(t, sec_lower)]
            if not matched_terms:
                continue

            # Skip if an existing risk rule already flagged this section for the same domain
            cat_words = {w for w in re.findall(r"[a-z]+", cat.lower()) if len(w) > 4}
            duplicate = any(
                ek[0] == sec_num
                and (
                    ek[1].lower() == cat.lower()
                    or bool(cat_words & set(re.findall(r"[a-z]+", ek[1].lower())))
                )
                for ek in existing_keys
            )
            if duplicate:
                continue

            sev = str(pb_rule.get("severity_if_missing", "HIGH")).upper()
            if sev not in SEVERITY_SCORES:
                sev = "HIGH"
            existing_keys.add((sec_num, f"Playbook: {cat}"))
            findings.append(
                {
                    "id": f"risk_{uuid.uuid4().hex[:8]}",
                    "category": f"Playbook: {cat}",
                    "severity": sev,
                    "score": SEVERITY_SCORES[sev],
                    "section_number": sec_num,
                    "section_title": sec_title,
                    "page_number": page_num,
                    "matched_excerpt": sec_text,
                    "quote_verified": True,
                    "quote_match_score": 1.0,
                    "detection_source": "playbook-engine",
                    "legal_rationale": (
                        f"Violates corporate playbook rule '{cat}': detected unacceptable term(s) "
                        f"({', '.join(matched_terms)}). Standard requirement: {pb_rule.get('standard_requirement', '')}"
                    ),
                    "suggested_mitigation": str(
                        pb_rule.get("standard_requirement", "Adopt corporate playbook fallback language.")
                    ),
                    "consensus_replacement": str(
                        pb_rule.get("preferred_fallback", sec_text)
                    ),
                }
            )
    return findings


async def auditor_node(state: ContractAnalysisState) -> ContractAnalysisState:
    """Hybrid LLM + Playbook + Regex Auditor with deterministic quote-grounding verification."""
    t0 = time.time()
    cb = state.get("progress_callback")
    playbook_name = state.get("playbook_name", "Standard Corporate Playbook")
    playbook_rules = state.get("playbook_rules") or []

    if cb:
        await cb(
            {
                "stage": "auditor",
                "status": "running",
                "round": 1,
                "message": f"Auditor Agent enforcing '{playbook_name}' ({len(playbook_rules)} playbook rules) + deep risk audit...",
            }
        )

    sections = state.get("sections") or []
    section_map: dict[str, dict[str, Any]] = {
        str(s.get("section_number", "1")): s for s in sections
    }
    identified_risks: list[dict[str, Any]] = []
    debate_transcript: list[dict[str, Any]] = list(state.get("debate_transcript") or [])
    seen_pairs: set[tuple[str, str]] = set()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0
    model_used = "contractmind-legal-sim"
    engine_mode = "fallback"

    # 1. Live LLM structured risk discovery (detects risks on ANY unseen contract wording + custom playbook)
    if llm_gateway.has_live_provider() and sections:
        sections_block = "\n\n".join(
            f"[Section {s.get('section_number', '1')} | Page {s.get('page_number', 1)} | {s.get('title', 'Clause')}]\n"
            f"{str(s.get('text', ''))[:1000]}"
            for s in sections[:18]
        )
        pb_block = "\n".join(
            f"- {r.get('category')} ({r.get('severity_if_missing', 'HIGH')}): {r.get('standard_requirement', '')}"
            for r in playbook_rules
        ) or "Standard enterprise commercial risk posture."

        llm_prompt = (
            f"Audit the contract '{state.get('title', 'Contract')}' against playbook '{playbook_name}'.\n"
            f"Playbook Rules:\n{pb_block}\n\n"
            f"Contract Sections:\n{sections_block}\n\n"
            "Identify every material legal/commercial risk (uncapped liability, missing consequential waiver, "
            "AI training on customer data, evergreen auto-renewal, immediate termination without cure, "
            "unlimited audits, asymmetric fee shifting, overbroad non-compete/exclusivity, unannounced subprocessors, "
            "punitive liquidated damages, or any Playbook violation).\n"
            "Return STRICT JSON with schema:\n"
            '{"risks": [{"section_number": "2", "category": "...", "severity": "CRITICAL|HIGH|MEDIUM|LOW", '
            '"quoted_excerpt": "exact verbatim snippet from that section", "legal_rationale": "...", '
            '"suggested_mitigation": "...", "consensus_replacement": "..."}]}'
        )
        parsed, llm_scan_res = await llm_gateway.generate_json(
            prompt=llm_prompt,
            system_prompt=(
                "You are an Enterprise Legal Compliance Auditor. Never hallucinate clauses. "
                "Only flag genuine risks supported by verbatim quotes from the provided sections."
            ),
            fallback_obj={"risks": []},
        )
        total_prompt_tokens += llm_scan_res.prompt_tokens
        total_completion_tokens += llm_scan_res.completion_tokens
        total_cost += llm_scan_res.estimated_cost_usd
        model_used = llm_scan_res.model
        if not llm_scan_res.is_fallback:
            engine_mode = "live"

        raw_llm_risks = (
            parsed.get("risks", []) if isinstance(parsed, dict)
            else (parsed if isinstance(parsed, list) else [])
        )
        for item in raw_llm_risks:
            if not isinstance(item, dict):
                continue
            sec_num = str(item.get("section_number", "")).strip()
            sec_obj = section_map.get(sec_num)
            if not sec_obj:
                continue
            sec_text = str(sec_obj.get("text", ""))
            cat = str(item.get("category", "Contractual Risk")).strip()
            key = (sec_num, cat)
            if key in seen_pairs:
                continue

            quoted = str(item.get("quoted_excerpt") or sec_text).strip()
            verified, match_score = verify_quote_against_section(quoted, sec_text)
            if not verified:
                # Anti-hallucination guardrail: reject ungrounded LLM claims
                continue

            sev = str(item.get("severity", "HIGH")).upper()
            if sev not in SEVERITY_SCORES:
                sev = "HIGH"
            seen_pairs.add(key)
            identified_risks.append(
                {
                    "id": f"risk_{uuid.uuid4().hex[:8]}",
                    "category": cat,
                    "severity": sev,
                    "score": SEVERITY_SCORES[sev],
                    "section_number": sec_num,
                    "section_title": str(sec_obj.get("title", "Clause")),
                    "page_number": int(sec_obj.get("page_number", 1) or 1),
                    "matched_excerpt": sec_text,
                    "verified_quote": quoted[:280],
                    "quote_verified": True,
                    "quote_match_score": match_score,
                    "detection_source": f"llm:{llm_scan_res.model}",
                    "legal_rationale": str(item.get("legal_rationale", "")).strip(),
                    "suggested_mitigation": str(item.get("suggested_mitigation", "")).strip(),
                    "consensus_replacement": str(item.get("consensus_replacement", "")).strip(),
                }
            )

    # 2. Deterministic high-precision baseline rules (hybrid safety net + offline engine)
    for sec in sections:
        sec_num = str(sec.get("section_number", "1"))
        sec_title = str(sec.get("title", "Clause"))
        sec_text = str(sec.get("text", ""))
        page_num = int(sec.get("page_number", 1) or 1)
        if not sec_text.strip():
            continue

        for rule in RISK_RULES:
            match = rule["pattern"].search(sec_text)
            if match:
                # Skip negated prohibitions (e.g., "shall never use Customer Data to train AI models")
                if rule["category"] == "AI Model Training on Proprietary Data":
                    prefix = sec_text[max(0, match.start() - 120) : match.start()]
                    last_sep = max(prefix.rfind("."), prefix.rfind("\n"), prefix.rfind(";"))
                    if last_sep != -1:
                        prefix = prefix[last_sep + 1 :]
                    if re.search(
                        r"\b(?:shall\s+not|will\s+not|must\s+not|never|prohibit(?:ed|s)?|forbid(?:den|s)?|strictly\s+prohibited)\b",
                        prefix,
                        re.IGNORECASE,
                    ):
                        continue
                cat = rule["category"]
                # Avoid duplicating if LLM already flagged same section + overlapping category
                cat_words = {w for w in re.findall(r"[a-z]+", cat.lower()) if len(w) > 4}
                already = any(
                    r["section_number"] == sec_num
                    and (
                        r["category"].lower() == cat.lower()
                        or bool(cat_words & set(re.findall(r"[a-z]+", r["category"].lower())))
                    )
                    for r in identified_risks
                )
                if already:
                    continue
                key = (sec_num, cat)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                sev = rule["severity"].upper()
                identified_risks.append(
                    {
                        "id": f"risk_{uuid.uuid4().hex[:8]}",
                        "category": cat,
                        "severity": sev,
                        "score": rule["score"],
                        "section_number": sec_num,
                        "section_title": sec_title,
                        "page_number": page_num,
                        "matched_excerpt": sec_text,
                        "verified_quote": match.group(0)[:280],
                        "quote_verified": True,
                        "quote_match_score": 1.0,
                        "detection_source": "hybrid-rule-engine",
                        "legal_rationale": rule["legal_rationale"],
                        "suggested_mitigation": rule["suggested_mitigation"],
                        "consensus_replacement": rule["consensus_replacement"],
                    }
                )

    # 3. Deterministic corporate Playbook rule enforcement
    pb_findings = _scan_playbook_violations(sections, playbook_rules, seen_pairs)
    identified_risks.extend(pb_findings)

    # Compute severity summary & quote verification metrics
    risk_summary: dict[str, Any] = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    verified_count = 0
    for r in identified_risks:
        sev_key = str(r.get("severity", "MEDIUM")).lower()
        if sev_key in risk_summary:
            risk_summary[sev_key] += 1
        if r.get("quote_verified"):
            verified_count += 1

    quote_verification_summary = {
        "verified_count": verified_count,
        "total_count": len(identified_risks),
        "faithfulness_pct": 100.0 if not identified_risks else round(100.0 * verified_count / len(identified_risks), 1),
    }

    # 4. Synthesize Auditor Executive Opening Statement
    risk_list_text = "\n".join(
        f"- [Section {r['section_number']}, Page {r.get('page_number', 1)}] {r['category']} ({r['severity']}): {r['legal_rationale']}"
        for r in identified_risks
    ) or "No critical deviations flagged."

    fallback_opening = (
        f"Auditor Agent completed a compliance sweep across {len(sections)} contract sections "
        f"under '{playbook_name}' ({len(playbook_rules)} policy rules enforced). "
        f"Identified {len(identified_risks)} quote-verified risk(s): "
        f"{risk_summary['critical']} Critical, {risk_summary['high']} High, {risk_summary['medium']} Medium. "
        "Immediate remediation is required to cap uncapped liabilities, block AI model training on proprietary data, and restore bilateral cure protections."
    )

    llm_res = await llm_gateway.generate(
        prompt=(
            f"You are the Enterprise Auditor Agent reviewing '{state.get('title', 'Contract')}' "
            f"under '{playbook_name}'.\n"
            f"Verified Risks:\n{risk_list_text}\n\n"
            "Write a concise 3-sentence legal opening statement demanding remediation."
        ),
        system_prompt="You are a rigorous Enterprise Legal Compliance Auditor.",
        fallback_text=fallback_opening,
    )
    total_prompt_tokens += llm_res.prompt_tokens
    total_completion_tokens += llm_res.completion_tokens
    total_cost += llm_res.estimated_cost_usd
    model_used = llm_res.model
    if not llm_res.is_fallback:
        engine_mode = "live"

    ts = datetime.now(timezone.utc).isoformat()
    debate_transcript.append(
        {
            "agent": "Auditor Agent",
            "role": "Enterprise Compliance Defender",
            "round": 1,
            "section_number": "ALL",
            "category": "Portfolio Risk Sweep",
            "argument": llm_res.text,
            "timestamp": ts,
        }
    )

    for r in identified_risks:
        debate_transcript.append(
            {
                "agent": "Auditor Agent",
                "role": "Enterprise Compliance Defender",
                "round": 1,
                "section_number": r["section_number"],
                "category": r["category"],
                "argument": (
                    f"[{r['severity']} · Quote Verified · Page {r.get('page_number', 1)}] "
                    f"Flagged Section {r['section_number']} ({r['section_title']}): "
                    f"{r['legal_rationale']} Recommended action: {r['suggested_mitigation']}"
                ),
                "timestamp": ts,
            }
        )

    elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    audit_logs = list(state.get("audit_logs") or [])
    audit_logs.append(
        {
            "agent_name": "Auditor Agent",
            "action": "hybrid_playbook_risk_audit",
            "model_name": model_used,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "latency_ms": max(elapsed_ms, llm_res.latency_ms),
            "estimated_cost_usd": round(total_cost, 8),
        }
    )

    if cb:
        await cb(
            {
                "stage": "auditor",
                "status": "completed",
                "round": 1,
                "engine_mode": engine_mode,
                "message": (
                    f"Auditor Agent flagged {len(identified_risks)} risks "
                    f"({quote_verification_summary['faithfulness_pct']}% quote-verified)."
                ),
            }
        )

    return {
        **state,
        "identified_risks": identified_risks,
        "risk_summary": risk_summary,
        "quote_verification_summary": quote_verification_summary,
        "engine_mode": engine_mode,
        "debate_transcript": debate_transcript,
        "audit_logs": audit_logs,
    }
