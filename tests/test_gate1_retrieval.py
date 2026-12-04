import os
import tempfile
import unittest

import numpy as np

from benchmark.retrieval.bm25 import BM25Retriever, tokenize_bm25
from benchmark.retrieval.dense import BGE_QUERY_PREFIX, DenseRetriever
from benchmark.retrieval.hybrid import HybridRRFRetriever
from benchmark.retrieval.metrics import (
    evaluate_gate1_arm,
    map_gold_span_to_chunks,
    parse_extracted_blocks,
)


class _StubEmbeddingModel:
    """Deterministic lightweight stub matching SentenceTransformer.encode()."""

    max_seq_length = 512

    class _Tok:
        model_max_length = 512

    tokenizer = _Tok()

    def __init__(self):
        self.seen_queries = []

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            self.seen_queries.append(texts)
            return self._vec(texts, normalize_embeddings)
        return np.vstack([self._vec(t, normalize_embeddings) for t in texts])

    def _vec(self, text: str, normalize: bool) -> np.ndarray:
        low = text.lower()
        v = np.array(
            [
                float(low.count("table") + low.count("html")),
                float(low.count("gradient") + low.count("ema")),
                float(low.count("attention") + low.count("decoder")),
                0.01,
            ],
            dtype=np.float32,
        )
        if normalize:
            v = v / (np.linalg.norm(v) + 1e-12)
        return v


def _make_chunks(n: int = 12) -> list[dict]:
    chunks = []
    for i in range(n):
        if i == 0:
            body = "HTML table markup improves structural table understanding."
        elif i == 1:
            body = "Gradient surgery uses EMA updates for multi-task stability."
        elif i == 2:
            body = "Self-attention decoder masking prevents leftward flow."
        else:
            body = f"Background filler passage number {i} without target terms."
        chunks.append({
            "chunk_id": f"p1_chunk_{i}",
            "paper_id": "p1",
            "section": "methods",
            "page": 1,
            "chunk_index": i,
            "text": f"Section: methods\n\n{body}",
        })
    return chunks


class TestGate1RetrievalArms(unittest.TestCase):
    def test_dense_ranking_prefix_and_tiebreak(self):
        chunks = _make_chunks(5)
        stub = _StubEmbeddingModel()
        dense = DenseRetriever(chunks, model=stub, offline=True)
        ranking = dense.rank("How does HTML table markup help?")
        self.assertEqual(len(stub.seen_queries), 1)
        self.assertTrue(stub.seen_queries[0].startswith(BGE_QUERY_PREFIX))
        self.assertEqual(ranking[0]["chunk_id"], "p1_chunk_0")
        self.assertEqual([r["rank"] for r in ranking], [1, 2, 3, 4, 5])
        # Deterministic tie-break on identical filler chunks (3 < 4)
        self.assertEqual(ranking[1]["chunk_id"], "p1_chunk_3")
        self.assertEqual(ranking[2]["chunk_id"], "p1_chunk_4")

    def test_bm25_tokenization_and_ranking(self):
        self.assertEqual(tokenize_bm25("EMA-based Gradient (1/sqrt(dk))"), ["ema", "based", "gradient", "1", "sqrt", "dk"])
        chunks = _make_chunks(6)
        bm25 = BM25Retriever(chunks, k1=1.5, b=0.75)
        ranking = bm25.rank("gradient EMA stability")
        self.assertEqual(ranking[0]["chunk_id"], "p1_chunk_1")
        self.assertEqual(len(ranking), 6)

    def test_rrf_score_and_deterministic_tiebreaking(self):
        chunks = _make_chunks(4)
        dense_rank = [
            {"chunk_id": "p1_chunk_0", "rank": 1},
            {"chunk_id": "p1_chunk_1", "rank": 2},
            {"chunk_id": "p1_chunk_2", "rank": 3},
            {"chunk_id": "p1_chunk_3", "rank": 4},
        ]
        bm25_rank = [
            {"chunk_id": "p1_chunk_1", "rank": 1},
            {"chunk_id": "p1_chunk_0", "rank": 2},
            {"chunk_id": "p1_chunk_3", "rank": 3},
            {"chunk_id": "p1_chunk_2", "rank": 4},
        ]
        hybrid = HybridRRFRetriever(chunks, k_rrf=60)
        fused = hybrid.fuse(dense_rank, bm25_rank)
        # chunk_0 and chunk_1 tie on RRF = 1/61 + 1/62; dense_rank=1 breaks tie for chunk_0
        expected_rrf = round(1.0 / 61 + 1.0 / 62, 8)
        self.assertEqual(fused[0]["chunk_id"], "p1_chunk_0")
        self.assertEqual(fused[1]["chunk_id"], "p1_chunk_1")
        self.assertEqual(fused[0]["score"], expected_rrf)
        self.assertEqual(fused[1]["score"], expected_rrf)
        # Reproducibility on repeat call
        self.assertEqual(fused, hybrid.fuse(dense_rank, bm25_rank))

    def test_empty_corpus_retrievers_safe(self):
        stub = _StubEmbeddingModel()
        self.assertEqual(DenseRetriever([], model=stub, offline=True).rank("q"), [])
        self.assertEqual(BM25Retriever([]).rank("q"), [])
        self.assertEqual(HybridRRFRetriever([]).fuse([], []), [])


class TestGoldMappingAndMetrics(unittest.TestCase):
    def test_gold_mapping_whitespace_and_overlapping_chunks(self):
        ext_text = (
            "Section: methods | Page: 2\n"
            "First sentence introduces the task.\n\n"
            "Second sentence states 65.43% accuracy."
        )
        blocks = parse_extracted_blocks(ext_text)
        quote = "First sentence introduces the task.\n\nSecond sentence states 65.43% accuracy."
        s = ext_text.index(quote)
        span = {"quote": quote, "start": s, "end": s + len(quote)}

        # Two overlapping chunks both contain the whitespace-normalized quote
        chunks = [
            {
                "chunk_id": "p_chunk_0",
                "paper_id": "p",
                "section": "methods",
                "page": 2,
                "chunk_index": 0,
                "text": "Section: methods\n\nPrefix words. First sentence introduces the task. Second sentence states 65.43% accuracy.",
            },
            {
                "chunk_id": "p_chunk_1",
                "paper_id": "p",
                "section": "methods",
                "page": 2,
                "chunk_index": 1,
                "text": "Section: methods\n\nFirst sentence introduces the task. Second sentence states 65.43% accuracy. Suffix words.",
            },
        ]
        mapped = map_gold_span_to_chunks("p", span, blocks, chunks)
        self.assertEqual(mapped["matched_chunk_ids"], ["p_chunk_0", "p_chunk_1"])
        self.assertEqual(mapped["match_type"], "exact_normalized")

    def test_cutoffs_5_8_10_multiple_gold_spans_and_unanswerable(self):
        # Question 1 has 2 gold spans: span A in chunk_0 (rank 1), span B in chunk_7 (rank 8)
        # -> fails @5 (all_gold_hit=0, first_gold_hit=1, span_recall=0.5), passes @8 and @10
        # Question 2 is unanswerable -> excluded from recall denominators!
        questions = [
            {
                "id": "q1",
                "paper_id": "p1",
                "type": "multi_target",
                "answerable": True,
                "mapped_spans": [
                    {"matched_chunk_ids": ["c0"]},
                    {"matched_chunk_ids": ["c7"]},
                ],
            },
            {
                "id": "q_unans",
                "paper_id": "p1",
                "type": "unanswerable",
                "answerable": False,
                "mapped_spans": [],
            },
        ]
        ranking = [{"chunk_id": f"c{i}", "rank": i + 1, "score": 1.0 - i * 0.05} for i in range(12)]
        res = evaluate_gate1_arm(questions, {"q1": ranking, "q_unans": ranking}, cutoffs=(5, 8, 10))
        agg = res["aggregate"]
        self.assertEqual(agg["n_answerable"], 1)
        self.assertEqual(agg["n_unanswerable"], 1)
        self.assertEqual(agg["all_gold_recall"]["@5"], 0.0)
        self.assertEqual(agg["first_gold_recall"]["@5"], 1.0)
        self.assertEqual(agg["mean_span_recall"]["@5"], 0.5)
        self.assertEqual(agg["all_gold_recall"]["@8"], 1.0)
        self.assertEqual(agg["all_gold_recall"]["@10"], 1.0)
        self.assertEqual(agg["all_gold_mrr"], round(1.0 / 8, 4))
        self.assertFalse(res["per_question"]["q_unans"]["answerable"])

    def test_empty_ranking_never_passes(self):
        questions = [
            {
                "id": "q1",
                "paper_id": "p1",
                "type": "definition",
                "answerable": True,
                "mapped_spans": [{"matched_chunk_ids": ["c0"]}],
            },
            {
                "id": "q_empty_gold_guard",
                "paper_id": "p1",
                "type": "definition",
                "answerable": True,
                "mapped_spans": [],
            },
        ]
        res = evaluate_gate1_arm(questions, {"q1": [], "q_empty_gold_guard": []}, cutoffs=(5, 8, 10))
        self.assertEqual(res["aggregate"]["all_gold_recall"]["@5"], 0.0)
        self.assertEqual(res["aggregate"]["all_gold_recall"]["@10"], 0.0)
        self.assertEqual(res["aggregate"]["all_gold_mrr"], 0.0)


if __name__ == "__main__":
    unittest.main()
