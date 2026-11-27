"""
Tasks 3-6: Test hypotheses H1-H4.
H1: Abstract missing/mislabeled?
H2: Section labeling errors (references includes appendix)?
H3: Noisy/garbage chunks?
H4: Chunk quality (sizes, headings, overlap)?
"""
import sys, os, json, statistics, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

random.seed(42)

def alpha_ratio(text):
    if not text:
        return 0.0
    return sum(1 for c in text if c.isalpha()) / len(text)

def load_stored():
    with open(os.path.join(os.path.dirname(__file__), "stored_chunks.json"), encoding="utf-8") as f:
        return json.load(f)

def load_sections():
    with open(os.path.join(os.path.dirname(__file__), "sections_dump.json"), encoding="utf-8") as f:
        return json.load(f)

def main():
    stored = load_stored()
    sections = load_sections()
    
    # ================ TASK 3: H1 - Abstract ================
    print("=" * 70)
    print("TASK 3: H1 - Abstract")
    print("=" * 70)
    
    abstract_chunks = [s for s in stored if s["metadata"]["section"] == "abstract"]
    print(f"\nChunks labeled 'abstract': {len(abstract_chunks)}")
    
    # Also search for abstract text in any chunk
    abstract_keywords = ["we propose a new simple network architecture", "the transformer", 
                         "based solely on attention mechanisms", "dispensing with recurrence"]
    
    for kw in abstract_keywords:
        matches = [(s["id"], s["metadata"]["section"], s["metadata"]["page"], s["document"][:150]) 
                   for s in stored if kw.lower() in s["document"].lower()]
        if matches:
            print(f"\n  Keyword '{kw[:50]}...' found in:")
            for m in matches:
                print(f"    id={m[0]}, section={m[1]}, page={m[2]}")
                print(f"    text: {m[3]}...")
        else:
            print(f"\n  Keyword '{kw[:50]}...' NOT FOUND in any chunk")
    
    for c in abstract_chunks:
        print(f"\n  Abstract chunk id={c['id']}, page={c['metadata']['page']}")
        print(f"  Length: {len(c['document'])} chars, {len(c['document'].split())} words")
        print(f"  Alpha ratio: {alpha_ratio(c['document']):.3f}")
        print(f"  Full text:\n  ---")
        print(f"  {c['document'][:500]}")
        print(f"  ---")
    
    # Check if abstract is merged with front_matter
    front_matter_chunks = [s for s in stored if s["metadata"]["section"] == "front_matter"]
    print(f"\n  Front matter chunks: {len(front_matter_chunks)}")
    for c in front_matter_chunks:
        has_abstract_text = any(kw.lower() in c["document"].lower() for kw in abstract_keywords)
        print(f"  id={c['id']}, page={c['metadata']['page']}, len={len(c['document'])}, "
              f"contains_abstract_text={has_abstract_text}")
        print(f"  First 300 chars: {c['document'][:300]}")
        print()
    
    # ================ TASK 4: H2 - Section Labels ================
    print("\n" + "=" * 70)
    print("TASK 4: H2 - Section Labels")
    print("=" * 70)
    
    # Distribution of section labels
    from collections import Counter, defaultdict
    label_counts = Counter()
    label_pages = defaultdict(set)
    
    for s in stored:
        label = s["metadata"]["section"]
        label_counts[label] += 1
        label_pages[label].add(s["metadata"]["page"])
    
    print("\nSection label distribution:")
    print(f"{'Label':<30} {'Count':>5}  Pages")
    print("-" * 70)
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        pages = sorted(label_pages[label])
        page_range = f"{min(pages)}-{max(pages)}" if len(pages) > 1 else str(pages[0])
        print(f"{label:<30} {count:>5}  {page_range} ({pages})")
    
    # Show all 'references' chunks with page
    print("\nAll chunks labeled 'references':")
    ref_chunks = [s for s in stored if s["metadata"]["section"] == "references"]
    for c in ref_chunks:
        ar = alpha_ratio(c["document"])
        print(f"  id={c['id']}, page={c['metadata']['page']}, "
              f"len={len(c['document'])}, alpha={ar:.3f}")
        print(f"  First 200: {c['document'][:200]}")
        print()
    
    # Analyze sections dump to trace section labeling
    print("\nSection-by-section trace (from section_parser output):")
    for sec in sections:
        content_preview = sec["content"][:100].replace("\n", " ")
        print(f"  section={sec['section']:<25} page={sec['page']:>2}  "
              f"len={len(sec['content']):>5}  preview: {content_preview}")
    
    # ================ TASK 5: H3 - Noisy/Garbage Chunks ================
    print("\n" + "=" * 70)
    print("TASK 5: H3 - Noisy/Garbage Chunks")
    print("=" * 70)
    
    noisy_ids = set()
    
    # Check for <EOS>, <pad>
    eos_chunks = [s for s in stored if "<EOS>" in s["document"] or "<pad>" in s["document"]]
    print(f"\nChunks containing '<EOS>' or '<pad>': {len(eos_chunks)}")
    for c in eos_chunks:
        noisy_ids.add(c["id"])
        print(f"  id={c['id']}, section={c['metadata']['section']}, page={c['metadata']['page']}")
        print(f"  First 200: {c['document'][:200]}")
        print()
    
    # Low alpha ratio
    low_alpha = [s for s in stored if alpha_ratio(s["document"]) < 0.6]
    print(f"Chunks with alpha ratio < 0.6: {len(low_alpha)}")
    for c in low_alpha:
        noisy_ids.add(c["id"])
        ar = alpha_ratio(c["document"])
        print(f"  id={c['id']}, section={c['metadata']['section']}, page={c['metadata']['page']}, "
              f"alpha={ar:.3f}, len={len(c['document'])}")
        print(f"  First 200: {c['document'][:200]}")
        print()
    
    # Short chunks (< 100 chars)
    short_chunks = [s for s in stored if len(s["document"]) < 100]
    print(f"Chunks shorter than 100 chars: {len(short_chunks)}")
    for c in short_chunks:
        noisy_ids.add(c["id"])
        print(f"  id={c['id']}, section={c['metadata']['section']}, page={c['metadata']['page']}, "
              f"len={len(c['document'])}")
        print(f"  Full text: {c['document']}")
        print()
    
    # Save noisy IDs for later
    with open(os.path.join(os.path.dirname(__file__), "noisy_ids.json"), "w") as f:
        json.dump(sorted(noisy_ids), f, indent=2)
    print(f"Total unique noisy chunk IDs: {len(noisy_ids)}")
    
    # ================ TASK 6: H4 - Chunk Quality ================
    print("\n" + "=" * 70)
    print("TASK 6: H4 - Chunk Quality")
    print("=" * 70)
    
    char_lengths = [len(s["document"]) for s in stored]
    word_counts = [len(s["document"].split()) for s in stored]
    
    print(f"\nChunk size distribution (chars):")
    print(f"  Min: {min(char_lengths)}")
    print(f"  Max: {max(char_lengths)}")
    print(f"  Mean: {statistics.mean(char_lengths):.0f}")
    print(f"  Median: {statistics.median(char_lengths):.0f}")
    print(f"  Stdev: {statistics.stdev(char_lengths):.0f}")
    
    print(f"\nChunk size distribution (words):")
    print(f"  Min: {min(word_counts)}")
    print(f"  Max: {max(word_counts)}")
    print(f"  Mean: {statistics.mean(word_counts):.0f}")
    print(f"  Median: {statistics.median(word_counts):.0f}")
    print(f"  Stdev: {statistics.stdev(word_counts):.0f}")
    
    # Histogram (text-based)
    print(f"\nWord count histogram:")
    bins = [0, 50, 100, 200, 300, 400, 500, 600]
    for i in range(len(bins) - 1):
        count = sum(1 for w in word_counts if bins[i] <= w < bins[i+1])
        bar = "#" * count
        print(f"  {bins[i]:>4}-{bins[i+1]:>4}: {count:>3} {bar}")
    count = sum(1 for w in word_counts if w >= bins[-1])
    print(f"  {bins[-1]:>4}+   : {count:>3} {'#' * count}")
    
    # Check if chunk text includes section heading or paper title
    title_text = "attention is all you need"
    chunks_with_title = [s for s in stored if title_text in s["document"].lower()]
    print(f"\nChunks containing paper title: {len(chunks_with_title)}")
    for c in chunks_with_title:
        print(f"  id={c['id']}, section={c['metadata']['section']}")
    
    # Check if section heading appears in chunk text
    heading_in_chunk = 0
    for s in stored:
        section = s["metadata"]["section"].replace("_", " ")
        if section.lower() in s["document"].lower()[:200]:
            heading_in_chunk += 1
    print(f"Chunks with section heading in text: {heading_in_chunk} / {len(stored)}")
    print("  (Note: section_parser.py line 106 strips heading text from body content)")
    
    # 5 random chunks verbatim
    print(f"\n5 randomly chosen chunks verbatim:")
    sample = random.sample(stored, min(5, len(stored)))
    for c in sample:
        print(f"\n--- id={c['id']}, section={c['metadata']['section']}, page={c['metadata']['page']} ---")
        print(c["document"][:800])
        if len(c["document"]) > 800:
            print(f"  ... [{len(c['document']) - 800} more chars]")
        print("---")

if __name__ == "__main__":
    main()
