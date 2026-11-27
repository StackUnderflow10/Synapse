"""
Task 1 & 2: Read the code pipeline, dump all stored chunks from ChromaDB, and
regenerate chunks from the PDF to compare.
Outputs: debug/chunks_dump.csv
"""
import sys, os, csv, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser
from app.ingestion.chunker import PaperChunker
from app.config import CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, PAPERS_DIR
import chromadb

def alpha_ratio(text):
    if not text:
        return 0.0
    alpha = sum(1 for c in text if c.isalpha())
    return alpha / len(text)

def approx_tokens(text):
    """Rough token count: words + punctuation tokens."""
    return len(text.split())

def main():
    # --- DUMP STORED INDEX ---
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name="research_papers")
    
    # Get ALL stored data
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    stored_count = len(stored["ids"])
    print(f"\n=== CHROMA COLLECTION ===")
    print(f"Collection name: {collection.name}")
    # Chroma collection metadata (distance metric, etc.)
    meta = collection.metadata
    print(f"Collection metadata: {meta}")
    print(f"Stored chunk count: {stored_count}")
    
    # Write CSV
    csv_path = os.path.join(os.path.dirname(__file__), "chunks_dump.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "section", "page", "chunk_index",
            "char_length", "word_count", "alpha_ratio",
            "first_200_chars"
        ])
        for i in range(stored_count):
            doc = stored["documents"][i]
            meta_i = stored["metadatas"][i]
            writer.writerow([
                stored["ids"][i],
                meta_i.get("section", ""),
                meta_i.get("page", ""),
                meta_i.get("chunk_index", ""),
                len(doc),
                len(doc.split()),
                f"{alpha_ratio(doc):.3f}",
                doc[:200].replace("\n", " ").replace("\r", " ")
            ])
    print(f"Wrote {csv_path} with {stored_count} rows")
    
    # --- REGENERATE CHUNKS FROM PDF ---
    pdf_path = PAPERS_DIR / "1706.03762.pdf"
    if not pdf_path.exists():
        print(f"WARNING: PDF not found at {pdf_path}")
        return
    
    parser = PDFParser()
    pages = parser.parse(str(pdf_path))
    
    section_parser = SectionParser()
    sections = section_parser.organize(pages)
    
    chunker = PaperChunker()
    new_chunks = chunker.create_chunks("1706.03762", sections)
    
    print(f"\n=== REGENERATED FROM PDF ===")
    print(f"Pages: {len(pages)}")
    print(f"Sections: {len(sections)}")
    print(f"Chunks: {len(new_chunks)}")
    print(f"Config: CHUNK_SIZE={CHUNK_SIZE}, CHUNK_OVERLAP={CHUNK_OVERLAP}")
    
    # Compare counts
    if len(new_chunks) != stored_count:
        print(f"\n*** MISMATCH: Stored={stored_count}, Regenerated={len(new_chunks)} ***")
    else:
        print(f"\nCounts match: {stored_count}")
    
    # Check if stored IDs match regenerated IDs
    stored_ids = set(stored["ids"])
    regen_ids = set(c["chunk_id"] for c in new_chunks)
    only_in_stored = stored_ids - regen_ids
    only_in_regen = regen_ids - stored_ids
    if only_in_stored:
        print(f"IDs only in stored (stale?): {sorted(only_in_stored)}")
    if only_in_regen:
        print(f"IDs only in regenerated (missing from index?): {sorted(only_in_regen)}")
    
    # Save regenerated sections for other scripts
    sections_path = os.path.join(os.path.dirname(__file__), "sections_dump.json")
    with open(sections_path, "w", encoding="utf-8") as f:
        json.dump(sections, f, indent=2, ensure_ascii=False)
    print(f"Wrote {sections_path}")
    
    # Save regenerated chunks for other scripts
    chunks_path = os.path.join(os.path.dirname(__file__), "regen_chunks.json")
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(new_chunks, f, indent=2, ensure_ascii=False)
    print(f"Wrote {chunks_path}")
    
    # Dump full stored docs + metadata for other scripts
    stored_path = os.path.join(os.path.dirname(__file__), "stored_chunks.json")
    stored_data = []
    for i in range(stored_count):
        stored_data.append({
            "id": stored["ids"][i],
            "document": stored["documents"][i],
            "metadata": stored["metadatas"][i],
            "embedding": list(stored["embeddings"][i]) if stored["embeddings"] is not None else None
        })
    with open(stored_path, "w", encoding="utf-8") as f:
        json.dump(stored_data, f, indent=2, ensure_ascii=False)
    print(f"Wrote {stored_path}")

if __name__ == "__main__":
    main()
