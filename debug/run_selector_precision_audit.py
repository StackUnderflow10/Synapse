"""
Task 14: Offline Selector Precision and Retrieval Audit (debug/run_selector_precision_audit.py).
Zero live Ollama calls. Inspects debug/post_segmentation_validation.json,
debug/qa_evaluation_draft.json, and debug/stored_chunks_condition_B.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from debug.run_post_segmentation_validation import expand_structured_units
from debug.test_segmentation_and_attribution import segment_chunk_structured


def get_gold_unit_ids_for_retrieved(passages_summary, supporting_evidence, snapshot):
    """
    Map existing supporting_evidence quotes (without inventing new gold labels)
    onto segmented unit IDs for each retrieved chunk, and also detect
    supporting_evidence items whose chunk_id was NOT retrieved in top_k=5.
    """
    retrieved_by_cid = {p["chunk_id"]: p["eid"] for p in passages_summary}
    gold_unit_ids = []
    unretrieved_evidence = []
    unit_map = {}
    chunk_units_by_eid = {}

    for p in passages_summary:
        eid = p["eid"]
        cid = p["chunk_id"]
        chunk = snapshot[cid]
        _, ev_units, _ = segment_chunk_structured(chunk["document"], chunk["metadata"], eid, cid)
        chunk_units_by_eid[eid] = [u["id"] for u in ev_units]
        for u in ev_units:
            unit_map[u["id"]] = u

    for ev in supporting_evidence:
        cid = ev["chunk_id"]
        quote = ev["quote"]
        if cid not in retrieved_by_cid:
            unretrieved_evidence.append(ev)
            continue
        eid = retrieved_by_cid[cid]
        chunk_doc = snapshot[cid]["document"]
        q_start = chunk_doc.find(quote)
        if q_start == -1:
            continue
        q_end = q_start + len(quote)
        for uid in chunk_units_by_eid[eid]:
            u = unit_map[uid]
            # Unit overlaps the gold supporting_evidence quote span
            if not (u["end"] <= q_start or u["start"] >= q_end):
                if uid not in gold_unit_ids:
                    gold_unit_ids.append(uid)

    return gold_unit_ids, unretrieved_evidence, unit_map, chunk_units_by_eid


def compute_set_metrics(unit_ids, gold_unit_ids, unit_map, expected_chunks):
    total = len(unit_ids)
    relevant = [uid for uid in unit_ids if uid in gold_unit_ids]
    irrelevant = [uid for uid in unit_ids if uid not in gold_unit_ids]

    selected_chunks = {unit_map[uid]["chunk_id"] for uid in unit_ids}
    expected_set = set(expected_chunks)
    gold_chunk_hits = selected_chunks & expected_set

    unit_prec = len(relevant) / total if total else 0.0
    unit_rec = len(relevant) / len(gold_unit_ids) if gold_unit_ids else 0.0
    irr_ratio = len(irrelevant) / total if total else 0.0

    chunk_prec = len(gold_chunk_hits) / len(selected_chunks) if selected_chunks else 0.0
    chunk_rec = len(gold_chunk_hits) / len(expected_set) if expected_set else 0.0

    return {
        "total_units": total,
        "relevant_units": relevant,
        "irrelevant_units": irrelevant,
        "unit_precision": round(unit_prec, 4),
        "unit_recall_within_retrieved": round(unit_rec, 4),
        "irrelevant_unit_ratio": round(irr_ratio, 4),
        "gold_chunk_precision": round(chunk_prec, 4),
        "gold_chunk_recall": round(chunk_rec, 4),
    }


def main():
    with open("debug/post_segmentation_validation.json", encoding="utf-8") as f:
        val_data = json.load(f)
    with open("debug/qa_evaluation_draft.json", encoding="utf-8") as f:
        draft = {ex["id"]: ex for ex in json.load(f)}
    with open("debug/stored_chunks_condition_B.json", encoding="utf-8") as f:
        snapshot = {c["id"]: c for c in json.load(f)}

    # Manual / annotated fact-coverage counts from Task 13 inspection (not invented):
    # qa_01: A=4/5, B=5/5; qa_02: A=1/3, B=3/3; qa_03: A=1.5/3, B=2.5/3;
    # qa_06: A=3/3, B=3/3; qa_10: A=1/3, B=1/3
    fact_cov_map = {
        "qa_01": {"A": "4/5", "B": "5/5", "A_complete": False},
        "qa_02": {"A": "1/3", "B": "3/3", "A_complete": False},
        "qa_03": {"A": "1.5/3", "B": "2.5/3", "A_complete": False},
        "qa_06": {"A": "3/3", "B": "3/3", "A_complete": True},
        "qa_10": {"A": "1/3", "B": "1/3", "A_complete": False},
    }

    audit_results = {}

    for qid, qres in val_data["examples"].items():
        ex = draft[qid]
        passages = qres["retrieved_passages"]
        expected_chunks = qres["expected_chunks"]

        gold_unit_ids, unretrieved_ev, unit_map, chunk_units_by_eid = (
            get_gold_unit_ids_for_retrieved(passages, ex["supporting_evidence"], snapshot)
        )

        sel_ids = qres["condition_A"]["unit_ids"]
        exp_ids = qres["condition_B"]["unit_ids"]
        added_ids = qres["condition_B"]["added_unit_ids"]

        # Failure categories A-E
        cat_a_unknown = qres["unknown_ids"]
        cat_b_non_gold_chunk = [
            uid for uid in sel_ids if unit_map[uid]["chunk_id"] not in expected_chunks
        ]
        cat_c_gold_chunk_irrelevant = [
            uid
            for uid in sel_ids
            if unit_map[uid]["chunk_id"] in expected_chunks and uid not in gold_unit_ids
        ]
        cat_d_missed_relevant = [uid for uid in gold_unit_ids if uid not in sel_ids]
        cat_e_unretrieved = [
            {"chunk_id": ev["chunk_id"], "section": ev["section"], "page": ev["page"]}
            for ev in unretrieved_ev
        ]

        metrics_a = compute_set_metrics(sel_ids, gold_unit_ids, unit_map, expected_chunks)
        metrics_b = compute_set_metrics(exp_ids, gold_unit_ids, unit_map, expected_chunks)

        added_relevant = [uid for uid in added_ids if uid in gold_unit_ids]
        added_irrelevant = [uid for uid in added_ids if uid not in gold_unit_ids]

        # Expansion Policy Diagnostics (offline only)
        # Policy A: Expand every selected unit (same as Condition B)
        pol_a_ids = exp_ids
        # Policy B: Expand only selections from gold chunks (diagnostic upper bound)
        sel_gold_only = [uid for uid in sel_ids if unit_map[uid]["chunk_id"] in expected_chunks]
        pol_b_expanded_gold = expand_structured_units(sel_gold_only, unit_map, chunk_units_by_eid, window_size=1)
        # Include unselected non-gold selections unexpanded to isolate expansion policy effect
        pol_b_ids = sorted(
            set(sel_ids) | {u["unit_id"] for u in pol_b_expanded_gold},
            key=lambda x: (int(x.split(".")[0][1:]), int(x.split(".")[1][1:])),
        )
        # Policy C: Do not expand when Condition A already covers all required facts
        pol_c_ids = sel_ids if fact_cov_map[qid]["A_complete"] else exp_ids

        pol_a_metrics = compute_set_metrics(pol_a_ids, gold_unit_ids, unit_map, expected_chunks)
        pol_b_metrics = compute_set_metrics(pol_b_ids, gold_unit_ids, unit_map, expected_chunks)
        pol_c_metrics = compute_set_metrics(pol_c_ids, gold_unit_ids, unit_map, expected_chunks)

        audit_results[qid] = {
            "failure_categories": {
                "A_unknown_ids": cat_a_unknown,
                "B_valid_non_gold_chunk_ids": cat_b_non_gold_chunk,
                "C_valid_gold_chunk_irrelevant_ids": cat_c_gold_chunk_irrelevant,
                "D_missed_relevant_ids_in_retrieved": cat_d_missed_relevant,
                "E_unretrieved_gold_evidence": cat_e_unretrieved,
            },
            "gold_unit_ids_in_retrieved": gold_unit_ids,
            "condition_A_metrics": {
                **metrics_a,
                "fact_coverage": fact_cov_map[qid]["A"],
            },
            "condition_B_metrics": {
                **metrics_b,
                "fact_coverage": fact_cov_map[qid]["B"],
                "added_relevant_units": added_relevant,
                "added_irrelevant_units": added_irrelevant,
            },
            "expansion_policies": {
                "policy_A_expand_all": pol_a_metrics,
                "policy_B_expand_gold_chunks_only_diag": pol_b_metrics,
                "policy_C_skip_if_complete_eval_only": pol_c_metrics,
            },
        }

        print(f"\n=== {qid} ===")
        print(f"  Gold units in retrieved: {gold_unit_ids}")
        print(f"  Cat A (unknown):         {cat_a_unknown}")
        print(f"  Cat B (non-gold chunk):  {cat_b_non_gold_chunk}")
        print(f"  Cat C (gold-chunk irr):  {cat_c_gold_chunk_irrelevant}")
        print(f"  Cat D (missed relevant): {cat_d_missed_relevant}")
        print(f"  Cat E (unretrieved):     {cat_e_unretrieved}")
        print(
            f"  Cond A: unit_P={metrics_a['unit_precision']:.3f}, unit_R={metrics_a['unit_recall_within_retrieved']:.3f}, "
            f"irr_ratio={metrics_a['irrelevant_unit_ratio']:.3f}, chunk_P={metrics_a['gold_chunk_precision']:.3f}, chunk_R={metrics_a['gold_chunk_recall']:.3f}"
        )
        print(
            f"  Cond B: unit_P={metrics_b['unit_precision']:.3f}, unit_R={metrics_b['unit_recall_within_retrieved']:.3f}, "
            f"irr_ratio={metrics_b['irrelevant_unit_ratio']:.3f}, +rel={added_relevant}, +irr={added_irrelevant}"
        )
        print(
            f"  Policies (irr_ratio): A={pol_a_metrics['irrelevant_unit_ratio']:.3f}, "
            f"B(gold-expand)={pol_b_metrics['irrelevant_unit_ratio']:.3f}, "
            f"C(skip-complete)={pol_c_metrics['irrelevant_unit_ratio']:.3f}"
        )

    # qa_10 retrieval audit summary from post_segmentation_validation.json
    qa10_ret = val_data["qa_10_retrieval_audit"]
    top15 = qa10_ret["top_k_15_ranking"]
    fig_ranks = {
        "Figure_5_chunk_25": next((r["rank"] for r in top15 if r["chunk_id"] == "1706.03762_chunk_25"), None),
        "Figure_3_chunk_23": next((r["rank"] for r in top15 if r["chunk_id"] == "1706.03762_chunk_23"), None),
        "Figure_4_chunk_24": next((r["rank"] for r in top15 if r["chunk_id"] == "1706.03762_chunk_24"), None),
    }
    print("\n=== qa_10 RETRIEVAL AUDIT ===")
    print(f"  Figure ranks: {fig_ranks}")
    print(f"  top_k=5:  { [r['chunk_id'] for r in top15[:5]] }")
    print(f"  top_k=6:  { [r['chunk_id'] for r in top15[:6]] }")

    out = {
        "methodology_note": (
            "Gold unit IDs are derived deterministically by character-span overlap with "
            "existing supporting_evidence quotes in debug/qa_evaluation_draft.json. "
            "unit_recall_within_retrieved uses retrieved gold units as denominator; "
            "unretrieved gold evidence is tracked separately in Category E."
        ),
        "per_question": audit_results,
        "qa_10_retrieval_audit": {
            "figure_ranks": fig_ranks,
            "top_5_chunks": [r["chunk_id"] for r in top15[:5]],
            "top_6_chunks": [r["chunk_id"] for r in top15[:6]],
            "top_10_chunks": [r["chunk_id"] for r in top15[:10]],
            "top_15_chunks": [r["chunk_id"] for r in top15[:15]],
            "retrieved_but_unselected": ["1706.03762_chunk_23"],
            "retrieval_miss_at_top_5": ["1706.03762_chunk_24"],
        },
    }

    out_path = "debug/selector_precision_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved audit to {out_path}")


if __name__ == "__main__":
    main()
