"""Word (.docx) OpenXML Track Changes, Native Margin Comments, & Clean Executable export engine."""
from __future__ import annotations

import io
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Pt, RGBColor


AUTHOR_NAME = "ContractMind Legal AI"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
COMMENTS_REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments"
COMMENTS_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decision_label(accepted: bool | None) -> str:
    if accepted is True:
        return "Accepted"
    if accepted is False:
        return "Rejected"
    return "Pending"


def _append_plain_run(paragraph: Any, text: str) -> None:
    if not text:
        return
    run = paragraph.add_run(text)
    run.font.size = Pt(10.5)
    run.font.name = "Calibri"


def _append_w_del(paragraph: Any, rev_id: int, ts: str, text: str) -> None:
    """Inject native OpenXML <w:del> track changes deletion element."""
    if not text:
        return
    del_el = OxmlElement("w:del")
    del_el.set(qn("w:id"), str(rev_id))
    del_el.set(qn("w:author"), AUTHOR_NAME)
    del_el.set(qn("w:date"), ts)

    r_el = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rpr.append(OxmlElement("w:strike"))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "DC2626")
    rpr.append(color)
    r_el.append(rpr)

    del_text = OxmlElement("w:delText")
    del_text.set(qn("xml:space"), "preserve")
    del_text.text = text
    r_el.append(del_text)
    del_el.append(r_el)

    paragraph._p.append(del_el)


def _append_w_ins(paragraph: Any, rev_id: int, ts: str, text: str) -> None:
    """Inject native OpenXML <w:ins> track changes insertion element."""
    if not text:
        return
    ins_el = OxmlElement("w:ins")
    ins_el.set(qn("w:id"), str(rev_id))
    ins_el.set(qn("w:author"), AUTHOR_NAME)
    ins_el.set(qn("w:date"), ts)

    r_el = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    u_el = OxmlElement("w:u")
    u_el.set(qn("w:val"), "single")
    rpr.append(u_el)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "16A34A")
    rpr.append(color)
    r_el.append(rpr)

    t_el = OxmlElement("w:t")
    t_el.set(qn("xml:space"), "preserve")
    t_el.text = text
    r_el.append(t_el)
    ins_el.append(r_el)

    paragraph._p.append(ins_el)


def _attach_comment_range(paragraph: Any, comment_id: int) -> None:
    """Wrap a paragraph's runs with native OpenXML <w:commentRangeStart/End> + <w:commentReference>."""
    start_el = OxmlElement("w:commentRangeStart")
    start_el.set(qn("w:id"), str(comment_id))
    paragraph._p.insert(0, start_el)

    end_el = OxmlElement("w:commentRangeEnd")
    end_el.set(qn("w:id"), str(comment_id))
    paragraph._p.append(end_el)

    ref_run = OxmlElement("w:r")
    ref_el = OxmlElement("w:commentReference")
    ref_el.set(qn("w:id"), str(comment_id))
    ref_run.append(ref_el)
    paragraph._p.append(ref_run)


def _inject_comments_part(docx_bytes: bytes, comments: list[dict[str, Any]], ts: str) -> bytes:
    """Attach valid OpenXML word/comments.xml, relationship, and Content_Types override into .docx."""
    if not comments:
        return docx_bytes

    comment_nodes: list[str] = []
    for c in comments:
        cid = int(c["id"])
        author = xml_escape(str(c.get("author", AUTHOR_NAME)))
        initials = xml_escape(str(c.get("initials", "CM")))
        lines = [ln.strip() for ln in str(c.get("text", "")).splitlines() if ln.strip()]
        p_xml = "".join(
            f'<w:p><w:r><w:t xml:space="preserve">{xml_escape(ln)}</w:t></w:r></w:p>'
            for ln in (lines or ["ContractMind Legal AI review note."])
        )
        comment_nodes.append(
            f'<w:comment w:id="{cid}" w:author="{author}" w:date="{ts}" w:initials="{initials}">'
            f"{p_xml}</w:comment>"
        )

    comments_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:comments xmlns:w="{W_NS}">'
        + "".join(comment_nodes)
        + "</w:comments>"
    ).encode("utf-8")

    src_buf = io.BytesIO(docx_bytes)
    out_buf = io.BytesIO()
    with zipfile.ZipFile(src_buf, "r") as zin, zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                xml_str = data.decode("utf-8")
                if "/word/comments.xml" not in xml_str:
                    override = (
                        f'<Override PartName="/word/comments.xml" '
                        f'ContentType="{COMMENTS_CONTENT_TYPE}"/>'
                    )
                    xml_str = xml_str.replace("</Types>", f"{override}</Types>")
                data = xml_str.encode("utf-8")
            elif item.filename == "word/_rels/document.xml.rels":
                xml_str = data.decode("utf-8")
                if "comments.xml" not in xml_str:
                    # Find unused rId
                    root = ET.fromstring(xml_str)
                    existing_ids = {el.attrib.get("Id", "") for el in root}
                    rid_num = len(existing_ids) + 10
                    while f"rId{rid_num}" in existing_ids:
                        rid_num += 1
                    rel = (
                        f'<Relationship Id="rId{rid_num}" Type="{COMMENTS_REL_TYPE}" '
                        f'Target="comments.xml"/>'
                    )
                    xml_str = xml_str.replace("</Relationships>", f"{rel}</Relationships>")
                data = xml_str.encode("utf-8")
            zout.writestr(item, data)

        zout.writestr("word/comments.xml", comments_xml)

    out_buf.seek(0)
    return out_buf.getvalue()


def _enable_track_revisions(doc: Document) -> None:
    """Enable <w:trackRevisions/> in document settings so Word opens with Track Changes active."""
    settings_el = doc.settings.element
    if settings_el.find(qn("w:trackRevisions")) is None:
        settings_el.append(parse_xml(f'<w:trackRevisions {nsdecls("w")}/>'))


def _build_margin_comment_text(rl: dict[str, Any]) -> str:
    parts = [
        f"[{str(rl.get('risk_severity', 'MEDIUM')).upper()} | {_decision_label(rl.get('accepted'))}] "
        f"{rl.get('category', 'Contractual Risk')}",
        f"Auditor & Arbiter Rationale: {rl.get('legal_rationale', '')}",
    ]
    if rl.get("opposing_rebuttal"):
        parts.append(f"Opposing Counsel Position: {rl['opposing_rebuttal']}")
    if rl.get("precedent_category"):
        parts.append(
            f"SEC EDGAR / LEDGAR Precedent ({rl['precedent_category']}): "
            f"{str(rl.get('precedent_excerpt', ''))[:180]}"
        )
    if rl.get("quote_verified"):
        parts.append(f"Grounding: Quote Verified (Page {rl.get('page_number', 1)}).")
    return "\n".join(p for p in parts if p.strip())


def export_to_docx(contract: Any) -> bytes:
    """Generate a .docx containing summary table, native OpenXML Track Changes, and Word Margin Comments."""
    doc = Document()
    _enable_track_revisions(doc)

    ts = _iso_utc_now()
    title = getattr(contract, "title", "Contract Agreement")
    playbook = getattr(contract, "playbook_name", "Standard Corporate Playbook")
    risk_score = getattr(contract, "overall_risk_score", 0.0)
    redlines: list[dict[str, Any]] = list(getattr(contract, "redlines", None) or [])
    sections: list[dict[str, Any]] = list(getattr(contract, "extracted_sections", None) or [])

    # Document Header
    heading = doc.add_heading(f"{title} — Legal Redline Review", level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.LEFT

    meta = doc.add_paragraph()
    meta_run = meta.add_run(
        f"Playbook: {playbook}  |  Composite Risk Score: {risk_score}/100  |  Generated: {ts}"
    )
    meta_run.font.size = Pt(9.5)
    meta_run.font.color.rgb = RGBColor(0x78, 0x71, 0x6C)

    # Redline Overview Table
    doc.add_heading("Redline Decision Summary", level=1)
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    headers = ["Section", "Severity", "Risk Category", "Decision Status"]
    for idx, label in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = label
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)

    for rl in redlines:
        row_cells = table.add_row().cells
        row_cells[0].text = f"Section {rl.get('section_number', '?')}"
        row_cells[1].text = str(rl.get("risk_severity", "MEDIUM")).upper()
        row_cells[2].text = str(rl.get("category") or rl.get("diff_type", "modification"))
        row_cells[3].text = _decision_label(rl.get("accepted"))

    # Detailed Clause-by-Clause Track Changes + Native Margin Comments
    doc.add_heading("Clause-by-Clause Track Changes", level=1)
    redline_by_section: dict[str, list[dict[str, Any]]] = {}
    for rl in redlines:
        sec_key = str(rl.get("section_number", "")).strip()
        redline_by_section.setdefault(sec_key, []).append(rl)

    rev_counter = 1
    comment_counter = 1
    comments_list: list[dict[str, Any]] = []

    def _render_redline_paragraph(rl: dict[str, Any], fallback_text: str = "") -> None:
        nonlocal rev_counter, comment_counter
        accepted = rl.get("accepted")
        p = doc.add_paragraph()
        if accepted is False:
            _append_plain_run(p, rl.get("original_text", fallback_text))
        else:
            tokens = rl.get("diff_tokens") or []
            if tokens:
                for tok in tokens:
                    t_type = tok.get("type", "equal")
                    t_val = tok.get("text", "")
                    if t_type == "equal":
                        _append_plain_run(p, t_val)
                    elif t_type == "delete":
                        _append_w_del(p, rev_counter, ts, t_val)
                        rev_counter += 1
                    elif t_type == "insert":
                        _append_w_ins(p, rev_counter, ts, t_val)
                        rev_counter += 1
            else:
                _append_w_del(p, rev_counter, ts, rl.get("original_text", ""))
                rev_counter += 1
                _append_w_ins(p, rev_counter, ts, rl.get("suggested_text", ""))
                rev_counter += 1

        cid = comment_counter
        comment_counter += 1
        _attach_comment_range(p, cid)
        comments_list.append(
            {
                "id": cid,
                "author": AUTHOR_NAME,
                "initials": "CM",
                "text": _build_margin_comment_text(rl),
            }
        )

    if sections:
        for sec in sections:
            sec_num = str(sec.get("section_number", "")).strip()
            sec_title = str(sec.get("title", "Clause")).strip()
            sec_text = str(sec.get("text", "")).strip()
            sec_redlines = redline_by_section.get(sec_num, [])

            if sec_redlines:
                status_tags = ", ".join(
                    f"{rl.get('risk_severity', 'MEDIUM')}: {_decision_label(rl.get('accepted'))}"
                    for rl in sec_redlines
                )
                doc.add_heading(
                    f"Section {sec_num}: {sec_title} [{status_tags}]", level=2
                )
                for idx_rl, rl in enumerate(sec_redlines, start=1):
                    if len(sec_redlines) > 1:
                        sub_h = doc.add_paragraph()
                        sub_r = sub_h.add_run(
                            f"Issue {idx_rl} of {len(sec_redlines)} — {rl.get('category', 'Clause Revision')}:"
                        )
                        sub_r.bold = True
                        sub_r.font.size = Pt(9.5)
                    rationale = rl.get("legal_rationale", "")
                    if rationale:
                        rp = doc.add_paragraph()
                        rr = rp.add_run(
                            f"Legal Rationale ({_decision_label(rl.get('accepted'))}): {rationale}"
                        )
                        rr.italic = True
                        rr.font.size = Pt(9)
                        rr.font.color.rgb = RGBColor(0x8E, 0x53, 0x33)
                    _render_redline_paragraph(rl, sec_text)
            else:
                doc.add_heading(f"Section {sec_num}: {sec_title}", level=2)
                p = doc.add_paragraph()
                _append_plain_run(p, sec_text)
    else:
        for rl in redlines:
            sec_num = rl.get("section_number", "?")
            doc.add_heading(
                f"Section {sec_num} [{_decision_label(rl.get('accepted'))}]", level=2
            )
            _render_redline_paragraph(rl)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return _inject_comments_part(buf.getvalue(), comments_list, ts)


def export_clean_docx(contract: Any) -> bytes:
    """Generate a clean execution-ready .docx baking in accepted redlines without duplicating multi-risk sections."""
    doc = Document()
    title = getattr(contract, "title", "Contract Agreement")
    playbook = getattr(contract, "playbook_name", "Standard Corporate Playbook")
    redlines: list[dict[str, Any]] = list(getattr(contract, "redlines", None) or [])
    sections: list[dict[str, Any]] = list(getattr(contract, "extracted_sections", None) or [])

    accepted_count = sum(1 for r in redlines if r.get("accepted") is True)
    heading = doc.add_heading(title, level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.LEFT

    subtitle = doc.add_paragraph()
    sub_run = subtitle.add_run(
        f"Clean Execution Draft  |  Playbook: {playbook}  |  {accepted_count} Accepted Revision(s) Incorporated"
    )
    sub_run.font.size = Pt(9.5)
    sub_run.font.color.rgb = RGBColor(0x57, 0x53, 0x4E)

    redline_by_section: dict[str, list[dict[str, Any]]] = {}
    for rl in redlines:
        sec_key = str(rl.get("section_number", "")).strip()
        redline_by_section.setdefault(sec_key, []).append(rl)

    if sections:
        for sec in sections:
            sec_num = str(sec.get("section_number", "")).strip()
            sec_title = str(sec.get("title", "Clause")).strip()
            sec_text = str(sec.get("text", "")).strip()
            sec_redlines = redline_by_section.get(sec_num, [])

            doc.add_heading(f"Section {sec_num}: {sec_title}", level=2)
            accepted_in_sec = [rl for rl in sec_redlines if rl.get("accepted") is True]
            if accepted_in_sec:
                # Merge unique accepted replacement paragraphs cleanly without duplicating original text
                seen_parts: list[str] = []
                for rl in accepted_in_sec:
                    sugg = str(rl.get("suggested_text", "")).strip()
                    if sugg and sugg not in seen_parts:
                        seen_parts.append(sugg)
                body_text = "\n\n".join(seen_parts) if seen_parts else sec_text
            else:
                # No accepted redlines in this section: emit clean original clause once
                body_text = sec_text

            p = doc.add_paragraph()
            _append_plain_run(p, body_text)
    else:
        for rl in redlines:
            doc.add_heading(f"Section {rl.get('section_number', '?')}", level=2)
            p = doc.add_paragraph()
            chosen = (
                rl.get("suggested_text", "")
                if rl.get("accepted") is True
                else rl.get("original_text", "")
            )
            _append_plain_run(p, str(chosen))

    # Execution signature block
    doc.add_heading("IN WITNESS WHEREOF", level=2)
    sig = doc.add_paragraph(
        "The parties hereto have caused this Agreement to be executed by their duly authorized representatives."
    )
    sig.paragraph_format.space_before = Pt(6)
    doc.add_paragraph("Company Authorized Signatory: ___________________________    Date: _______________")
    doc.add_paragraph("Counterparty Authorized Signatory: ______________________    Date: _______________")

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()
