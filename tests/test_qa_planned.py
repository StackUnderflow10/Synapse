import unittest
from unittest.mock import MagicMock, patch

from app.generation.qa import ResearchQA


@unittest.skip("Pending planned ResearchQA interface changes")
class TestResearchQAPlanned(unittest.TestCase):

    @patch("app.generation.qa.LLMService")
    @patch("app.generation.qa.PaperRetriever")
    def test_dependency_injection_avoids_constructing_new_services(
        self, mock_retriever_cls, mock_llm_cls
    ):
        injected_retriever = MagicMock()
        injected_llm = MagicMock()
        injected_retriever.retrieve.return_value = []

        qa = ResearchQA(retriever=injected_retriever, llm=injected_llm)
        qa.answer("What is self-attention?")

        mock_retriever_cls.assert_not_called()
        mock_llm_cls.assert_not_called()
        injected_retriever.retrieve.assert_called_once_with(
            "What is self-attention?", top_k=5
        )
        injected_llm.generate.assert_not_called()

    def test_empty_retrieval_returns_insufficient_evidence_and_skips_llm(self):
        injected_retriever = MagicMock()
        injected_llm = MagicMock()
        injected_retriever.retrieve.return_value = []

        qa = ResearchQA(retriever=injected_retriever, llm=injected_llm)
        result = qa.answer("What is the main contribution?")

        injected_retriever.retrieve.assert_called_once_with(
            "What is the main contribution?", top_k=5
        )
        injected_llm.generate.assert_not_called()
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["citations"], [])
        self.assertTrue(result["answer"])

    def test_valid_evidence_ids_map_to_citation_metadata_with_chunk_id(self):
        injected_retriever = MagicMock()
        injected_llm = MagicMock()
        injected_retriever.retrieve.return_value = [
            {
                "id": "1706.03762_chunk_3",
                "text": "The Transformer is the first transduction model relying entirely on self-attention.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "background",
                    "page": 2,
                },
                "distance": 0.42,
            },
            {
                "id": "1706.03762_chunk_7",
                "text": "We employ h = 8 parallel attention layers, or heads.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "model_architecture",
                    "page": 5,
                },
                "distance": 0.49,
            },
        ]
        injected_llm.generate.return_value = (
            "The Transformer relies entirely on self-attention [E1] "
            "and uses 8 parallel attention heads [E2]."
        )

        qa = ResearchQA(retriever=injected_retriever, llm=injected_llm)
        result = qa.answer("How does the Transformer work?")

        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(
            result["citations"],
            [
                {
                    "evidence_id": "E1",
                    "paper_id": "1706.03762",
                    "section": "background",
                    "page": 2,
                    "chunk_id": "1706.03762_chunk_3",
                },
                {
                    "evidence_id": "E2",
                    "paper_id": "1706.03762",
                    "section": "model_architecture",
                    "page": 5,
                    "chunk_id": "1706.03762_chunk_7",
                },
            ],
        )

    def test_unknown_evidence_ids_are_detected(self):
        injected_retriever = MagicMock()
        injected_llm = MagicMock()
        injected_retriever.retrieve.return_value = [
            {
                "id": "1706.03762_chunk_3",
                "text": "The Transformer relies entirely on self-attention.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "background",
                    "page": 2,
                },
                "distance": 0.42,
            }
        ]
        injected_llm.generate.return_value = (
            "The Transformer relies on self-attention [E1] and uses Adam [E99]."
        )

        qa = ResearchQA(retriever=injected_retriever, llm=injected_llm)
        result = qa.answer("What is the Transformer?")

        cited_ids = [c["evidence_id"] for c in result["citations"]]
        self.assertIn("E1", cited_ids)
        self.assertNotIn("E99", cited_ids)

    def test_answer_with_no_valid_citations_handled_explicitly(self):
        injected_retriever = MagicMock()
        injected_llm = MagicMock()
        injected_retriever.retrieve.return_value = [
            {
                "id": "1706.03762_chunk_3",
                "text": "The Transformer relies entirely on self-attention.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "background",
                    "page": 2,
                },
                "distance": 0.42,
            }
        ]
        injected_llm.generate.return_value = (
            "The Transformer is a sequence transduction model without any citation."
        )

        qa = ResearchQA(retriever=injected_retriever, llm=injected_llm)
        result = qa.answer("What is the Transformer?")

        self.assertEqual(result["citations"], [])
        self.assertTrue(result["insufficient_evidence"])

    def test_ollama_error_handled_without_fabricating_answer(self):
        injected_retriever = MagicMock()
        injected_llm = MagicMock()
        injected_retriever.retrieve.return_value = [
            {
                "id": "1706.03762_chunk_3",
                "text": "The Transformer relies entirely on self-attention.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "background",
                    "page": 2,
                },
                "distance": 0.42,
            }
        ]
        injected_llm.generate.side_effect = ConnectionError("Ollama daemon unreachable")

        qa = ResearchQA(retriever=injected_retriever, llm=injected_llm)
        result = qa.answer("What is the Transformer?")

        self.assertEqual(result["citations"], [])
        self.assertTrue(result["insufficient_evidence"])
        self.assertNotIn("self-attention", result["answer"].lower())


if __name__ == "__main__":
    unittest.main()
