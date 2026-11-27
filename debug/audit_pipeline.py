"""
Phase 1-4 Audit Script for Synapse Retrieval Pipeline
"""
import sys
import os
import json
import hashlib
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import CHROMA_DIR, PAPERS_DIR, EMBEDDING_MODEL
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser
from app.ingestion.chunker import PaperChunker
from sentence_transformers import SentenceTransformer
import chromadb

def get_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

def run_audit():
    print("=" * 80)
    print("PHASE 1 & 2: DATA FLOW & BASELINE AUDIT")
    print("=" * 80)

    # 1. Pipeline execution from scratch (current code)
    pdf_path = PAPERS_DIR / "1706.03762.pdf"
    print(f"1. Parsing PDF: {pdf_path}")
    parser = PDFParser()
    pages = parser.parse(str(pdf_path))
    print(f"   Pages parsed: {len(pages)}")

    sp = SectionParser()
    sections = sp.organize(pages)
    print(f"   Sections detected: {len(sections)}")
    unique_sections = list(dict.fromkeys(s["section"] for s in sections))
    print(f"   Unique section labels in order: {unique_sections}")

    chunker = PaperChunker()
    regen_chunks = chunker.create_chunks("1706.03762", sections)
    print(f"   Regenerated chunks count: {len(regen_chunks)}")

    # Check regenerated chunk text: does it have "Section: "?
    regen_has_section_prefix = sum(c["text"].startswith(f"Section: {c['section']}\n\n") for c in regen_chunks)
    print(f"   Regenerated chunks with 'Section: <name>\\n\\n' prefix: {regen_has_section_prefix}/{len(regen_chunks)}")

    # 2. Check stored_chunks.json
    stored_path = os.path.join(os.path.dirname(__file__), "stored_chunks.json")
    with open(stored_path, encoding="utf-8") as f:
        stored_chunks = json.load(f)
    print(f"\n2. stored_chunks.json count: {len(stored_chunks)}")
    stored_has_section_prefix = sum(s["document"].startswith(f"Section: {s['metadata']['section']}\n\n") for s in stored_chunks)
    print(f"   stored_chunks with 'Section: <name>\\n\\n' prefix: {stored_has_section_prefix}/{len(stored_chunks)}")

    # 3. Check ChromaDB
    print("\n3. Inspecting ChromaDB directly:")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection("research_papers")
    chroma_count = col.count()
    print(f"   ChromaDB collection 'research_papers' count: {chroma_count}")
    chroma_data = col.get(include=["documents", "metadatas", "embeddings"])
    chroma_has_prefix = sum(d.startswith("Section: ") for d in chroma_data["documents"])
    print(f"   ChromaDB documents starting with 'Section: ': {chroma_has_prefix}/{chroma_count}")

    # 4. Compare Regenerated vs stored_chunks.json vs ChromaDB
    print("\n4. Consistency checks across data sources:")
    # Match counts
    print(f"   Counts: Regen={len(regen_chunks)}, stored_chunks.json={len(stored_chunks)}, ChromaDB={chroma_count}")

    # Check ID uniqueness in regenerated
    regen_ids = [c["chunk_id"] for c in regen_chunks]
    print(f"   Regen chunk IDs unique: {len(regen_ids) == len(set(regen_ids))}")

    # Check if stored_chunks matches regen_chunks exactly
    text_mismatches = 0
    section_mismatches = 0
    page_mismatches = 0
    id_mismatches = 0

    min_len = min(len(regen_chunks), len(stored_chunks))
    for i in range(min_len):
        rc = regen_chunks[i]
        sc = stored_chunks[i]
        if rc["chunk_id"] != sc["id"]:
            id_mismatches += 1
        if rc["text"] != sc["document"]:
            text_mismatches += 1
            if text_mismatches <= 3:
                print(f"   Text mismatch at idx {i} (id {rc['chunk_id']}):")
                print(f"     Regen:  {repr(rc['text'][:60])}")
                print(f"     Stored: {repr(sc['document'][:60])}")
        if rc["section"] != sc["metadata"]["section"]:
            section_mismatches += 1
        if rc["page"] != sc["metadata"]["page"]:
            page_mismatches += 1

    print(f"   Regen vs stored_chunks.json: ID mismatches={id_mismatches}, Text mismatches={text_mismatches}, Section mismatches={section_mismatches}, Page mismatches={page_mismatches}")

    # Check stored_chunks.json vs ChromaDB
    chroma_id_to_idx = {cid: idx for idx, cid in enumerate(chroma_data["ids"])}
    chroma_text_mismatches = 0
    for sc in stored_chunks:
        cid = sc["id"]
        if cid not in chroma_id_to_idx:
            print(f"   Chroma missing ID: {cid}")
            continue
        c_idx = chroma_id_to_idx[cid]
        c_doc = chroma_data["documents"][c_idx]
        if c_doc != sc["document"]:
            chroma_text_mismatches += 1
    print(f"   stored_chunks.json vs ChromaDB text mismatches: {chroma_text_mismatches}")

    # 5. Check Embeddings: stored in ChromaDB vs freshly calculated
    print("\n5. Checking embeddings:")
    stored_embeddings_available = stored_chunks[0]["embedding"] is not None
    print(f"   stored_chunks.json has embeddings: {stored_embeddings_available}")
    chroma_has_embeddings = chroma_data["embeddings"] is not None and len(chroma_data["embeddings"]) > 0
    print(f"   ChromaDB has embeddings: {chroma_has_embeddings}")

    # Load model (offline)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print(f"   Loading embedding model {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Compute fresh embeddings of contextualized vs original
    contextualized_texts = [s["document"] for s in stored_chunks]
    original_texts = []
    for s in stored_chunks:
        pref = f"Section: {s['metadata']['section']}\n\n"
        txt = s["document"]
        if txt.startswith(pref):
            txt = txt[len(pref):]
        original_texts.append(txt)

    fresh_contextualized_emb = model.encode(contextualized_texts, normalize_embeddings=True)
    fresh_original_emb = model.encode(original_texts, normalize_embeddings=True)

    # Check normalization and dimensions
    print(f"   Embedding dimension: {fresh_contextualized_emb.shape[1]}")
    c_norms = np.linalg.norm(fresh_contextualized_emb, axis=1)
    o_norms = np.linalg.norm(fresh_original_emb, axis=1)
    print(f"   Contextualized embeddings L2 norms: min={c_norms.min():.6f}, max={c_norms.max():.6f}")
    print(f"   Original embeddings L2 norms: min={o_norms.min():.6f}, max={o_norms.max():.6f}")

    # Are original and contextualized embeddings actually different?
    cos_diffs = []
    for i in range(len(stored_chunks)):
        sim = np.dot(fresh_contextualized_emb[i], fresh_original_emb[i])
        cos_diffs.append(sim)
    print(f"   Cosine similarity between Original and Contextualized chunk embeddings:")
    print(f"     Min: {min(cos_diffs):.4f}, Max: {max(cos_diffs):.4f}, Mean: {np.mean(cos_diffs):.4f}")
    print(f"     Sample chunk 0 cos sim: {cos_diffs[0]:.4f}")
    print(f"     Sample chunk 1 cos sim: {cos_diffs[1]:.4f}")

    # Compare Chroma stored embeddings vs fresh contextualized embeddings
    if chroma_has_embeddings:
        max_diff = 0.0
        for i, cid in enumerate(chroma_data["ids"]):
            sc_idx = next(j for j, sc in enumerate(stored_chunks) if sc["id"] == cid)
            c_emb = np.array(chroma_data["embeddings"][i])
            f_emb = fresh_contextualized_emb[sc_idx]
            diff = np.max(np.abs(c_emb - f_emb))
            if diff > max_diff:
                max_diff = diff
        print(f"   Max absolute diff between ChromaDB stored embeddings and fresh contextualized embeddings: {max_diff:.8f}")

    # 6. Audit task89_evaluation.py execution flow
    print("\n" + "=" * 80)
    print("PHASE 1: EVALUATION SCRIPT AUDIT (debug/task89_evaluation.py)")
    print("=" * 80)
    print("   Does task89_evaluation.py query ChromaDB?")
    print("   -> NO! Line 137 loads stored_chunks.json directly.")
    print("   Does task89_evaluation.py use stored embeddings from JSON or ChromaDB?")
    print("   -> NO! Lines 184-193 re-encode original_texts and contextualized_texts with SentenceTransformer.")
    print("   What embeddings are passed to rank_dense in Experiments A, B, C, D, E_exclude_attention_visualizations?")
    print("   -> Line 242: doc_embeddings=contextualized_embeddings!")
    print("   What embeddings are used in Experiment F (Hybrid RRF)?")
    print("   -> Line 386: doc_embeddings=contextualized_embeddings!")
    print("   What embeddings are used in Experiment G (CrossEncoder)?")
    print("   -> Line 453: doc_embeddings=contextualized_embeddings!")
    print("   What chunk texts are used in BM25 (Experiment E)?")
    print("   -> Line 336: tokenized = [s['document'].lower().split() for s in stored] (uses contextualized_texts!)")
    print("   What chunk texts are searched by find_gold_rank in lines 245-247?")
    print("   -> Line 245 calls find_gold_rank without passing texts, so it defaults to s['document'] (contextualized_texts)!")

    # Check noisy_ids.json problem:
    with open(os.path.join(os.path.dirname(__file__), "noisy_ids.json")) as f:
        noisy_ids = json.load(f)
    print(f"\n   Audit of noisy_ids.json: {noisy_ids}")
    for nid in noisy_ids:
        matching = [s for s in stored_chunks if s["id"] == nid]
        if matching:
            m = matching[0]
            print(f"     ID {nid} in stored_chunks maps to: section={m['metadata']['section']}, page={m['metadata']['page']}, snippet={repr(m['document'][:60])}")
        else:
            print(f"     ID {nid} NOT FOUND in stored_chunks!")

    # Check attention_visualization_ids
    av_ids = [s["id"] for s in stored_chunks if s["metadata"]["section"] == "attention_visualizations"]
    print(f"\n   Chunks with section == 'attention_visualizations': {len(av_ids)}")
    for aid in av_ids:
        m = next(s for s in stored_chunks if s["id"] == aid)
        print(f"     {aid}: page={m['metadata']['page']}, snippet={repr(m['document'][:60])}")

    return {
        "stored_chunks": stored_chunks,
        "original_texts": original_texts,
        "contextualized_texts": contextualized_texts,
        "fresh_original_emb": fresh_original_emb,
        "fresh_contextualized_emb": fresh_contextualized_emb,
        "model": model,
    }

if __name__ == "__main__":
    run_audit()
