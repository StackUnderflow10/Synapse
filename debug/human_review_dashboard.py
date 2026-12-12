"""
Local Human Evidence Review Dashboard & Annotation Integrity Engine
(debug/human_review_dashboard.py).

Serves a local web UI (Python stdlib ThreadingHTTPServer) for:
  - Mapping Review (29 high-risk gold-span mappings + full-page/crop PNGs)
  - Answer Review (60 questions x 3 blinded arms X/Y/Z with deterministic randomization)

Strict integrity guarantees:
  - Never modifies original queue CSVs in `source_dir`.
  - Never auto-populates human labels or marks anything `visually_verified`.
  - Saves incrementally to `review_dir` (`mapping_annotations.csv`, `answer_annotations.csv`).
  - Validates allowed labels and prevents incomplete records from being exported.
"""
from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import random
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

DEFAULT_SOURCE_DIR = Path("benchmark/outputs/corrected_e2e_v2_sidecar_20261212_093957")
DEFAULT_REVIEW_DIR = Path("benchmark/reviews/human_review_20261212")

ALLOWED_MAPPING_DECISIONS = (
    "correct_structured_extraction",
    "correct_prose_representation",
    "incorrect_structured_classification",
    "incorrect_extracted_content",
    "ambiguous_source_evidence",
    "unusable_visual_extraction",
    "corrected_extracted_content",
)
ALLOWED_REVIEW_STATUSES = ("reviewed", "needs_followup")
ALLOWED_ANSWER_LABELS = ("yes", "no", "partial", "na")

ANSWER_LABEL_FIELDS = (
    "human_semantically_correct",
    "human_fully_supported_by_cited_evidence",
    "human_correct_citation",
    "human_correct_page",
    "human_numerical_claims_correct",
    "human_table_relationships_correct",
    "human_unsupported_or_fabricated_claims",
    "human_correct_abstention",
)

MAPPING_EXTRA_FIELDS = ("review_timestamp_utc",)
ANSWER_EXTRA_FIELDS = (
    "anonymous_arm_label",
    "reviewer_identity",
    "human_review_status",
    "review_timestamp_utc",
)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_deterministic_arm_mapping(
    answer_rows: list[dict[str, str]],
    seed: int = 42,
) -> dict[str, dict[str, str]]:
    """
    Create a deterministic per-question mapping between anonymous labels (X, Y, Z)
    and actual arm names.
    """
    qids = sorted({r["question_id"] for r in answer_rows})
    arms_by_q: dict[str, list[str]] = {}
    for r in answer_rows:
        arms_by_q.setdefault(r["question_id"], [])
        if r["arm"] not in arms_by_q[r["question_id"]]:
            arms_by_q[r["question_id"]].append(r["arm"])

    rng = random.Random(seed)
    labels = ("X", "Y", "Z")
    mapping: dict[str, dict[str, str]] = {}
    for qid in qids:
        arms = sorted(arms_by_q[qid])
        shuffled = list(arms)
        rng.shuffle(shuffled)
        mapping[qid] = {labels[i]: shuffled[i] for i in range(len(shuffled))}
    return mapping


def initialize_review_workspace(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    review_dir: Path = DEFAULT_REVIEW_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Initialize `review_dir` from `source_dir` without overwriting existing
    annotations if the workspace already exists (safe resume).
    """
    review_dir.mkdir(parents=True, exist_ok=True)
    map_src = source_dir / "human_mapping_review_queue.csv"
    ans_src = source_dir / "human_answer_review_queue.csv"

    map_dst = review_dir / "mapping_annotations.csv"
    ans_dst = review_dir / "answer_annotations.csv"
    arm_map_path = review_dir / "anonymous_arm_mapping.json"

    if not map_dst.exists():
        m_fields, m_rows = _read_csv(map_src)
        for col in MAPPING_EXTRA_FIELDS:
            if col not in m_fields:
                m_fields.append(col)
        for r in m_rows:
            r.setdefault("review_timestamp_utc", "")
        _write_csv(map_dst, m_fields, m_rows)

    if not arm_map_path.exists() or not ans_dst.exists():
        a_fields, a_rows = _read_csv(ans_src)
        arm_mapping = build_deterministic_arm_mapping(a_rows, seed=seed)
        if not arm_map_path.exists():
            arm_map_path.write_text(json.dumps(arm_mapping, indent=2), encoding="utf-8")
        else:
            arm_mapping = json.loads(arm_map_path.read_text(encoding="utf-8"))

        if not ans_dst.exists():
            for col in ANSWER_EXTRA_FIELDS:
                if col not in a_fields:
                    a_fields.append(col)
            for r in a_rows:
                qmap = arm_mapping[r["question_id"]]
                inv = {v: k for k, v in qmap.items()}
                r["anonymous_arm_label"] = inv[r["arm"]]
                r.setdefault("reviewer_identity", "")
                r.setdefault("human_review_status", "")
                r.setdefault("review_timestamp_utc", "")
            _write_csv(ans_dst, a_fields, a_rows)

    write_reviewer_guide(review_dir)
    return validate_all_annotations(review_dir)


def write_reviewer_guide(review_dir: Path) -> None:
    guide = """# Synapse Human Evidence Review Guide

## 1. Mapping Review (29 High-Risk Spans)
Compare the original PDF page (`full_page_image_path`) and crop (`crop_image_path`) against the V2 prose preview and V3.1 structured preview.
- **Allowed `human_decision_category`:**
  - `correct_structured_extraction`
  - `correct_prose_representation`
  - `incorrect_structured_classification`
  - `incorrect_extracted_content`
  - `ambiguous_source_evidence`
  - `unusable_visual_extraction`
  - `corrected_extracted_content` (must include corrected text in `human_corrected_content`)
- **Allowed `human_review_status`:** `reviewed` or `needs_followup`.
- **Required fields for `reviewed`:** `reviewer_identity`, `human_decision_category`, `human_approved_mapping`, `human_review_status`.

## 2. Answer Review (60 Questions x 3 Blinded Arms: X, Y, Z)
- Arms are anonymized per question (`X`, `Y`, `Z`) until all 180 records are reviewed.
- Inspect **raw model output**, **post-gate answer**, and each **`[E#]` evidence passage** before revealing `expected_answer`.
- **Distinguish citation-gate rejections from genuine model abstentions:** if the raw answer gave a substantive response without `[E#]` citations and was rejected by the gate, do NOT score it as a clean model abstention.
- **Allowed label values (`yes`, `no`, `partial`, `na`):**
  - `human_semantically_correct`
  - `human_fully_supported_by_cited_evidence`
  - `human_correct_citation`
  - `human_correct_page`
  - `human_numerical_claims_correct`
  - `human_table_relationships_correct`
  - `human_unsupported_or_fabricated_claims`
  - `human_correct_abstention`
- **Required fields for `reviewed`:** `reviewer_identity`, `human_review_status`, and all 8 `human_*` labels.
"""
    (review_dir / "reviewer_guide.md").write_text(guide, encoding="utf-8")


def validate_mapping_record(row: dict[str, str]) -> list[str]:
    errors: list[str] = []
    status = (row.get("human_review_status") or "").strip()
    if not status:
        return []  # Pending record
    if status not in ALLOWED_REVIEW_STATUSES:
        errors.append(f"{row.get('span_id')}: invalid human_review_status '{status}'")
    if not (row.get("reviewer_identity") or "").strip():
        errors.append(f"{row.get('span_id')}: missing reviewer_identity")
    dec = (row.get("human_decision_category") or "").strip()
    if dec and dec not in ALLOWED_MAPPING_DECISIONS:
        errors.append(f"{row.get('span_id')}: invalid human_decision_category '{dec}'")
    if status == "reviewed":
        if not dec:
            errors.append(f"{row.get('span_id')}: missing human_decision_category for reviewed record")
        if not (row.get("human_approved_mapping") or "").strip():
            errors.append(f"{row.get('span_id')}: missing human_approved_mapping for reviewed record")
        if dec == "corrected_extracted_content" and not (row.get("human_corrected_content") or "").strip():
            errors.append(f"{row.get('span_id')}: corrected_extracted_content requires human_corrected_content")
    return errors


def validate_answer_record(row: dict[str, str]) -> list[str]:
    errors: list[str] = []
    status = (row.get("human_review_status") or "").strip()
    rid = f"{row.get('question_id')}:{row.get('anonymous_arm_label') or row.get('arm')}"
    if not status:
        # Check if any label was partially filled without status
        any_filled = any((row.get(k) or "").strip() for k in ANSWER_LABEL_FIELDS)
        if any_filled:
            errors.append(f"{rid}: labels provided without human_review_status")
        return errors
    if status not in ALLOWED_REVIEW_STATUSES:
        errors.append(f"{rid}: invalid human_review_status '{status}'")
    if not (row.get("reviewer_identity") or "").strip():
        errors.append(f"{rid}: missing reviewer_identity")
    for field in ANSWER_LABEL_FIELDS:
        val = (row.get(field) or "").strip()
        if val and val not in ALLOWED_ANSWER_LABELS:
            errors.append(f"{rid}: invalid {field} '{val}'")
        if status == "reviewed" and not val:
            errors.append(f"{rid}: missing {field} for reviewed record")
    return errors


def validate_all_annotations(review_dir: Path) -> dict[str, Any]:
    """Validate mapping & answer annotations and write progress + validation reports."""
    _, m_rows = _read_csv(review_dir / "mapping_annotations.csv")
    _, a_rows = _read_csv(review_dir / "answer_annotations.csv")

    m_errors: list[str] = []
    m_counts = {"total": len(m_rows), "reviewed": 0, "needs_followup": 0, "pending": 0}
    for r in m_rows:
        m_errors.extend(validate_mapping_record(r))
        st = (r.get("human_review_status") or "").strip()
        if st == "reviewed":
            m_counts["reviewed"] += 1
        elif st == "needs_followup":
            m_counts["needs_followup"] += 1
        else:
            m_counts["pending"] += 1

    a_errors: list[str] = []
    a_counts = {"total": len(a_rows), "reviewed": 0, "needs_followup": 0, "pending": 0}
    by_arm: dict[str, dict[str, int]] = {}
    for r in a_rows:
        a_errors.extend(validate_answer_record(r))
        st = (r.get("human_review_status") or "").strip()
        arm = r.get("arm", "unknown")
        by_arm.setdefault(arm, {"total": 0, "reviewed": 0, "needs_followup": 0, "pending": 0})
        by_arm[arm]["total"] += 1
        if st == "reviewed":
            a_counts["reviewed"] += 1
            by_arm[arm]["reviewed"] += 1
        elif st == "needs_followup":
            a_counts["needs_followup"] += 1
            by_arm[arm]["needs_followup"] += 1
        else:
            a_counts["pending"] += 1
            by_arm[arm]["pending"] += 1

    progress = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mapping_review": m_counts,
        "answer_review": a_counts,
        "answer_review_by_arm": by_arm,
        "all_answer_reviews_complete": a_counts["reviewed"] == a_counts["total"] and a_counts["total"] > 0,
    }
    (review_dir / "review_progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")

    validation = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid": not m_errors and not a_errors,
        "mapping_errors": m_errors,
        "answer_errors": a_errors,
        "progress": progress,
    }
    (review_dir / "annotation_validation_report.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    return validation


def save_mapping_annotation(review_dir: Path, payload: dict[str, str]) -> dict[str, Any]:
    fields, rows = _read_csv(review_dir / "mapping_annotations.csv")
    sid = payload.get("span_id", "")
    target = next((r for r in rows if r["span_id"] == sid), None)
    if target is None:
        raise ValueError(f"Unknown span_id: {sid}")
    updated = dict(target)
    for k in (
        "human_approved_mapping",
        "human_evidence_type_correction",
        "human_decision_category",
        "human_corrected_content",
        "reviewer_identity",
        "reviewer_notes",
        "human_review_status",
    ):
        if k in payload:
            updated[k] = str(payload[k]).strip()
    updated["review_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    errs = validate_mapping_record(updated)
    if errs:
        raise ValueError("; ".join(errs))
    target.update(updated)
    _write_csv(review_dir / "mapping_annotations.csv", fields, rows)
    return validate_all_annotations(review_dir)


def save_answer_annotation(review_dir: Path, payload: dict[str, str]) -> dict[str, Any]:
    fields, rows = _read_csv(review_dir / "answer_annotations.csv")
    qid = payload.get("question_id", "")
    anon = payload.get("anonymous_arm_label", "")
    target = next(
        (r for r in rows if r["question_id"] == qid and r["anonymous_arm_label"] == anon),
        None,
    )
    if target is None:
        raise ValueError(f"Unknown answer record: {qid}:{anon}")
    updated = dict(target)
    for k in (*ANSWER_LABEL_FIELDS, "human_reviewer_notes", "reviewer_identity", "human_review_status"):
        if k in payload:
            updated[k] = str(payload[k]).strip()
    updated["review_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    errs = validate_answer_record(updated)
    if errs:
        raise ValueError("; ".join(errs))
    target.update(updated)
    _write_csv(review_dir / "answer_annotations.csv", fields, rows)
    return validate_all_annotations(review_dir)


def export_completed_annotations(review_dir: Path, export_dir: Path) -> dict[str, Any]:
    """
    Export ONLY valid `reviewed` records into `export_dir` without modifying
    original queue CSVs. Refuses to export incomplete/invalid records as reviewed.
    """
    validation = validate_all_annotations(review_dir)
    if not validation["valid"]:
        raise ValueError(f"Validation errors present: {validation['mapping_errors'] + validation['answer_errors']}")

    export_dir.mkdir(parents=True, exist_ok=True)
    m_fields, m_rows = _read_csv(review_dir / "mapping_annotations.csv")
    a_fields, a_rows = _read_csv(review_dir / "answer_annotations.csv")

    m_done = [r for r in m_rows if r.get("human_review_status") == "reviewed"]
    a_done = [r for r in a_rows if r.get("human_review_status") == "reviewed"]

    _write_csv(export_dir / "completed_mapping_annotations.csv", m_fields, m_done)
    _write_csv(export_dir / "completed_answer_annotations.csv", a_fields, a_done)
    return {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_mapping_count": len(m_done),
        "completed_answer_count": len(a_done),
        "export_dir": str(export_dir),
    }


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Synapse Human Evidence Review</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f5f7fa; color: #1e293b; }
  header { background: #0f172a; color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; }
  .tabs button { margin-right: 8px; padding: 8px 14px; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
  .tabs button.active { background: #3b82f6; color: #fff; }
  .container { max-width: 1400px; margin: 18px auto; padding: 0 20px; }
  .bar { background: #fff; padding: 12px 16px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 16px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  .card { background: #fff; padding: 18px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 16px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; }
  pre { background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; white-space: pre-wrap; font-size: 12px; max-height: 260px; overflow-y: auto; }
  img { max-width: 100%; border: 1px solid #cbd5e1; border-radius: 4px; }
  label { display: block; font-size: 12px; font-weight: 600; margin-top: 8px; color: #475569; }
  input, select, textarea { width: 100%; padding: 6px 8px; margin-top: 3px; border: 1px solid #cbd5e1; border-radius: 4px; box-sizing: border-box; font-size: 13px; }
  button.primary { background: #2563eb; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; margin-top: 10px; }
  button.secondary { background: #e2e8f0; color: #0f172a; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #e2e8f0; }
  .badge.reviewed { background: #dcfce7; color: #166534; }
  .badge.needs_followup { background: #fef9c3; color: #854d0e; }
</style>
</head>
<body>
<header>
  <div><strong>Synapse Human Evidence Review Dashboard</strong></div>
  <div class="tabs">
    <button id="tabMap" class="active" onclick="switchTab('mapping')">Mapping Review (29)</button>
    <button id="tabAns" onclick="switchTab('answer')">Answer Review (180)</button>
  </div>
</header>
<div class="container">
  <div class="bar">
    <label style="margin:0">Reviewer ID: <input id="reviewerId" style="width:160px;display:inline-block" placeholder="your_name"/></label>
    <label style="margin:0">Status filter:
      <select id="statusFilter" style="width:140px;display:inline-block" onchange="render()">
        <option value="all">All</option>
        <option value="pending">Pending</option>
        <option value="reviewed">Reviewed</option>
        <option value="needs_followup">Needs Follow-up</option>
      </select>
    </label>
    <span id="progressSummary">Loading...</span>
    <button class="secondary" onclick="exportDone()">Export Completed</button>
    <span id="statusMsg" style="font-size:13px;color:#2563eb"></span>
  </div>
  <div id="content"></div>
</div>
<script>
let STATE = null;
let TAB = 'mapping';

async function loadState() {
  const r = await fetch('/api/state');
  STATE = await r.json();
  render();
}

function switchTab(t) {
  TAB = t;
  document.getElementById('tabMap').classList.toggle('active', t === 'mapping');
  document.getElementById('tabAns').classList.toggle('active', t === 'answer');
  render();
}

function matchFilter(st) {
  const f = document.getElementById('statusFilter').value;
  const norm = st || 'pending';
  return f === 'all' || f === norm;
}

function render() {
  if (!STATE) return;
  const p = STATE.progress;
  document.getElementById('progressSummary').textContent =
    `Mapping: ${p.mapping_review.reviewed}/${p.mapping_review.total} reviewed (${p.mapping_review.needs_followup} followup) | ` +
    `Answers: ${p.answer_review.reviewed}/${p.answer_review.total} reviewed (${p.answer_review.needs_followup} followup)`;

  const root = document.getElementById('content');
  if (TAB === 'mapping') {
    const items = STATE.mapping_rows.filter(r => matchFilter(r.human_review_status));
    root.innerHTML = items.map((r, i) => `
      <div class="card">
        <div><strong>${r.span_id}</strong> | Paper: ${r.paper_id} | Page: ${r.page} | Type: ${r.evidence_type}
          <span class="badge ${r.human_review_status}">${r.human_review_status || 'pending'}</span>
          ${r.review_requirement === 'True' ? '<span class="badge needs_followup">visual_review_required</span>' : ''}
          ${r.mapping_ambiguity === 'True' ? '<span class="badge needs_followup">ambiguous</span>' : ''}
        </div>
        <p><strong>Question:</strong> ${r.question_text}</p>
        <p><strong>Gold Quote:</strong> ${r.original_gold_quote}</p>
        <div class="grid2">
          <div>
            <strong>V2 (${r.v2_candidate_chunk_ids || 'none'})</strong>
            <pre>${r.extracted_text_preview}</pre>
            <strong>V3.1 (${r.v3_1_candidate_chunk_ids || 'none'}) [${r.extraction_method}]</strong>
            <pre>${r.structured_extraction_preview}</pre>
            <div><small>Proposed: ${r.proposed_mapping} | BBox: ${r.source_bbox}</small></div>
          </div>
          <div>
            ${r.crop_image_path ? `<div><strong>Crop:</strong><br/><img src="/assets/${r.crop_image_path}"/></div>` : ''}
            ${r.full_page_image_path ? `<details><summary>Full PDF Page ${r.page}</summary><img src="/assets/${r.full_page_image_path}"/></details>` : ''}
          </div>
        </div>
        <div class="grid3">
          <div>
            <label>Decision Category
              <select id="m_dec_${i}">
                <option value=""></option>
                ${STATE.allowed_mapping_decisions.map(d => `<option value="${d}" ${r.human_decision_category===d?'selected':''}>${d}</option>`).join('')}
              </select>
            </label>
            <label>Approved Mapping <input id="m_app_${i}" value="${r.human_approved_mapping||''}" placeholder="chunk_id or prose/structured"/></label>
          </div>
          <div>
            <label>Evidence Type Correction <input id="m_type_${i}" value="${r.human_evidence_type_correction||''}" placeholder="optional"/></label>
            <label>Review Status
              <select id="m_st_${i}">
                <option value=""></option>
                <option value="reviewed" ${r.human_review_status==='reviewed'?'selected':''}>reviewed</option>
                <option value="needs_followup" ${r.human_review_status==='needs_followup'?'selected':''}>needs_followup</option>
              </select>
            </label>
          </div>
          <div>
            <label>Corrected Content <textarea id="m_corr_${i}" rows="2">${r.human_corrected_content||''}</textarea></label>
            <label>Reviewer Notes <textarea id="m_notes_${i}" rows="2">${r.reviewer_notes||''}</textarea></label>
          </div>
        </div>
        <button class="primary" onclick="saveMap('${r.span_id}', ${i})">Save Mapping Review</button>
      </div>
    `).join('');
  } else {
    const byQ = {};
    for (const r of STATE.answer_rows) {
      if (!byQ[r.question_id]) byQ[r.question_id] = [];
      byQ[r.question_id].push(r);
    }
    const qGroups = Object.entries(byQ).filter(([qid, arr]) => arr.some(r => matchFilter(r.human_review_status)));
    root.innerHTML = qGroups.map(([qid, arr]) => `
      <div class="card">
        <div><strong>${qid}</strong> | Paper: ${arr[0].paper_id} | Type: ${arr[0].question_type} | Answerable: ${arr[0].answerable}</div>
        <p><strong>Question:</strong> ${arr[0].question}</p>
        <details><summary>Reveal Expected Answer (inspect evidence independently first)</summary><pre>${arr[0].expected_answer}</pre></details>
        <div class="grid3" style="margin-top:10px">
          ${arr.map(r => {
            const key = `${qid}_${r.anonymous_arm_label}`;
            return `
            <div style="border:1px solid #cbd5e1;border-radius:6px;padding:10px;">
              <div><strong>Blind Arm ${r.anonymous_arm_label}</strong> ${r.revealed_arm ? `(${r.revealed_arm})` : ''}
                <span class="badge ${r.human_review_status}">${r.human_review_status || 'pending'}</span>
              </div>
              <div><small>Outcome: ${r.generation_outcome} | Kind: ${r.semantic_output_kind}</small></div>
              <label>Raw Output</label><pre>${r.raw_model_output}</pre>
              <label>Post-Gate Answer</label><pre>${r.post_gate_answer}</pre>
              <details><summary>Retrieved Evidence</summary><pre>${r.retrieved_evidence_text}</pre></details>
              ${STATE.answer_label_fields.map(f => `
                <label>${f.replace('human_','')}
                  <select id="a_${f}_${key}">
                    <option value=""></option>
                    <option value="yes" ${r[f]==='yes'?'selected':''}>yes</option>
                    <option value="no" ${r[f]==='no'?'selected':''}>no</option>
                    <option value="partial" ${r[f]==='partial'?'selected':''}>partial</option>
                    <option value="na" ${r[f]==='na'?'selected':''}>na</option>
                  </select>
                </label>
              `).join('')}
              <label>Status
                <select id="a_st_${key}">
                  <option value=""></option>
                  <option value="reviewed" ${r.human_review_status==='reviewed'?'selected':''}>reviewed</option>
                  <option value="needs_followup" ${r.human_review_status==='needs_followup'?'selected':''}>needs_followup</option>
                </select>
              </label>
              <label>Notes <textarea id="a_notes_${key}" rows="2">${r.human_reviewer_notes||''}</textarea></label>
              <button class="primary" onclick="saveAns('${qid}', '${r.anonymous_arm_label}')">Save Arm ${r.anonymous_arm_label}</button>
            </div>`;
          }).join('')}
        </div>
      </div>
    `).join('');
  }
}

async function saveMap(spanId, i) {
  const rev = document.getElementById('reviewerId').value.trim();
  const payload = {
    span_id: spanId,
    reviewer_identity: rev,
    human_decision_category: document.getElementById(`m_dec_${i}`).value,
    human_approved_mapping: document.getElementById(`m_app_${i}`).value,
    human_evidence_type_correction: document.getElementById(`m_type_${i}`).value,
    human_review_status: document.getElementById(`m_st_${i}`).value,
    human_corrected_content: document.getElementById(`m_corr_${i}`).value,
    reviewer_notes: document.getElementById(`m_notes_${i}`).value,
  };
  const r = await fetch('/api/save_mapping', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const res = await r.json();
  document.getElementById('statusMsg').textContent = res.ok ? `Saved ${spanId}` : `Error: ${res.error}`;
  if (res.ok) await loadState();
}

async function saveAns(qid, anon) {
  const key = `${qid}_${anon}`;
  const payload = {
    question_id: qid,
    anonymous_arm_label: anon,
    reviewer_identity: document.getElementById('reviewerId').value.trim(),
    human_review_status: document.getElementById(`a_st_${key}`).value,
    human_reviewer_notes: document.getElementById(`a_notes_${key}`).value,
  };
  for (const f of STATE.answer_label_fields) {
    payload[f] = document.getElementById(`a_${f}_${key}`).value;
  }
  const r = await fetch('/api/save_answer', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const res = await r.json();
  document.getElementById('statusMsg').textContent = res.ok ? `Saved ${qid}:${anon}` : `Error: ${res.error}`;
  if (res.ok) await loadState();
}

async function exportDone() {
  const r = await fetch('/api/export', {method:'POST'});
  const res = await r.json();
  document.getElementById('statusMsg').textContent = res.ok
    ? `Exported ${res.result.completed_mapping_count} mapping + ${res.result.completed_answer_count} answer annotations`
    : `Export error: ${res.error}`;
}

loadState();
</script>
</body>
</html>
"""


def create_review_server(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    review_dir: Path = DEFAULT_REVIEW_DIR,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    initialize_review_workspace(source_dir, review_dir)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = unquote(self.path.split("?", 1)[0])
            if path == "/":
                data = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/state":
                val = validate_all_annotations(review_dir)
                _, m_rows = _read_csv(review_dir / "mapping_annotations.csv")
                _, a_rows = _read_csv(review_dir / "answer_annotations.csv")
                all_done = val["progress"]["all_answer_reviews_complete"]
                sanitized_answers = []
                for r in a_rows:
                    copy_r = {k: v for k, v in r.items() if k != "arm"}
                    copy_r["revealed_arm"] = r["arm"] if all_done else None
                    sanitized_answers.append(copy_r)
                self._send_json(200, {
                    "progress": val["progress"],
                    "valid": val["valid"],
                    "allowed_mapping_decisions": list(ALLOWED_MAPPING_DECISIONS),
                    "answer_label_fields": list(ANSWER_LABEL_FIELDS),
                    "mapping_rows": m_rows,
                    "answer_rows": sanitized_answers,
                })
                return

            if path.startswith("/assets/"):
                rel = path[len("/assets/"):].lstrip("/")
                asset_path = (source_dir / rel).resolve()
                if not str(asset_path).startswith(str(source_dir.resolve())) or not asset_path.is_file():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(str(asset_path))[0] or "application/octet-stream"
                raw = asset_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            path = unquote(self.path.split("?", 1)[0])
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            try:
                payload = json.loads(body) if body else {}
            except json.JSONDecodeError as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            try:
                if path == "/api/save_mapping":
                    val = save_mapping_annotation(review_dir, payload)
                    self._send_json(200, {"ok": True, "validation": val})
                elif path == "/api/save_answer":
                    val = save_answer_annotation(review_dir, payload)
                    self._send_json(200, {"ok": True, "validation": val})
                elif path == "/api/export":
                    res = export_completed_annotations(review_dir, review_dir / "exports")
                    self._send_json(200, {"ok": True, "result": res})
                else:
                    self._send_json(404, {"ok": False, "error": "Not found"})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Synapse Human Evidence Review Dashboard")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = create_review_server(args.source_dir, args.review_dir, args.host, args.port)
    print(f"Synapse Human Review Dashboard running at http://{args.host}:{args.port}/")
    print(f"Review workspace: {args.review_dir}")
    server.serve_forever()


if __name__ == "__main__":
    main()
