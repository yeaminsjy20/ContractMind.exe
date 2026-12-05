"""v3.0 regression tests: monotonic risk scoring, conditional Round 2 loop, native Word comments, PII precision, negation-aware playbook, auth JWT, and SSRF validation."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.graph import contract_graph
from app.agents.llm_client import _validate_ollama_url
from app.agents.nodes.redline_agent import compute_monotonic_risk_score
from app.main import app
from app.services.pdf_processor import process_raw_text, redact_pii
from app.services.playbook_engine import evaluate_playbook_compliance
from app.services.sample_contracts import SAMPLE_CONTRACTS


def test_monotonic_risk_score_never_drops_when_adding_risks() -> None:
    s1 = compute_monotonic_risk_score([{"severity": "CRITICAL"}])
    s2 = compute_monotonic_risk_score([{"severity": "CRITICAL"}, {"severity": "MEDIUM"}])
    s3 = compute_monotonic_risk_score(
        [{"severity": "CRITICAL"}, {"severity": "MEDIUM"}, {"severity": "HIGH"}]
    )
    assert s1 < s2 < s3 <= 100.0


def test_pii_redaction_avoids_false_positives_on_ids() -> None:
    clean = redact_pii("Contract ID 20261205001 and Patent No 10987654 for $15000000.")
    assert "[REDACTED_BANK_ACCT]" not in clean
    assert "20261205001" in clean
    sensitive = redact_pii("Wire Account: 987654321012 and Routing No: 021000021.")
    assert sensitive.count("[REDACTED_BANK_ACCT]") == 2


def test_playbook_negation_awareness() -> None:
    class DummyContract:
        id = "neg-1"
        raw_text = "Neither party shall have unlimited liability under this Agreement."
        redlines = []
        playbook_name = "Standard Corporate Playbook"

    class DummyPlaybook:
        name = "Standard Corporate Playbook"
        rules = [
            {
                "category": "Limitation of Liability",
                "standard_requirement": "Mutual cap",
                "unacceptable_terms": ["unlimited liability"],
                "preferred_fallback": "Cap at 12 months.",
                "severity_if_missing": "CRITICAL",
            }
        ]

    res = evaluate_playbook_compliance(DummyContract(), DummyPlaybook())
    assert res["adherence_score"] == 100.0
    assert res["rule_checks"][0]["status"] == "COMPLIANT"


def test_ollama_url_ssrf_guard() -> None:
    assert _validate_ollama_url("http://localhost:11434") == "http://localhost:11434"
    assert _validate_ollama_url("https://ollama.example.com/") == "https://ollama.example.com"
    with pytest.raises(ValueError):
        _validate_ollama_url("http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError):
        _validate_ollama_url("http://internal.corp:8080")


@pytest.mark.asyncio
async def test_multi_round_negotiation_and_quote_verification() -> None:
    parsed = process_raw_text(SAMPLE_CONTRACTS["saas"]["text"])
    state = {
        "contract_id": "v3-round2-test",
        "title": SAMPLE_CONTRACTS["saas"]["title"],
        "raw_text": parsed["raw_text"],
        "sections": parsed["sections"],
        "playbook_name": "Standard Corporate Playbook",
        "playbook_rules": [],
        "negotiation_stance": "aggressive",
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
    assert final["negotiation_round"] == 2
    assert final["quote_verification_summary"]["faithfulness_pct"] == 100.0
    assert any(rl.get("negotiation_rounds") == 2 for rl in final["redlines"])
    assert len(final["audit_logs"]) == 4


def test_v3_docx_margin_comments_and_auth_check() -> None:
    with TestClient(app) as client:
        # Unauthenticated /auth/me must return authenticated=False
        r_me = client.get("/api/v1/auth/me")
        assert r_me.status_code == 200
        assert r_me.json()["authenticated"] is False

        # Verify DOCX contains native word/comments.xml margin comments
        r_demo = client.post("/api/v1/contracts/demo/saas?negotiation_stance=aggressive")
        assert r_demo.status_code == 201
        cid = r_demo.json()["id"]

        r_docx = client.get(f"/api/v1/analysis/{cid}/export/docx")
        assert r_docx.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_docx.content)) as zf:
            names = set(zf.namelist())
            assert "word/comments.xml" in names
            comments_xml = zf.read("word/comments.xml").decode("utf-8")
            assert "w:comment" in comments_xml
            assert "ContractMind Legal AI" in comments_xml
            doc_xml = zf.read("word/document.xml").decode("utf-8")
            assert "w:commentRangeStart" in doc_xml
            assert "w:commentReference" in doc_xml

        # Clean up
        client.delete(f"/api/v1/contracts/{cid}")
