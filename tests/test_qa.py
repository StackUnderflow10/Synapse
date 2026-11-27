import unittest
from unittest.mock import patch

from app.generation.prompts import (
    QA_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_RESPONSE,
)
from app.generation.qa import ResearchQA


class TestResearchQA(unittest.TestCase):

    @patch("app.generation.qa.LLMService")
    @patch("app.generation.qa.PaperRetriever")
    def test_empty_retrieval_returns_no_evidence_and_skips_llm(
        self, mock_retriever_cls, mock_llm_cls
    ):
        mock_retriever = mock_retriever_cls.return_value
        mock_llm = mock_llm_cls.return_value
        mock_retriever.retrieve.return_value = []

        qa = ResearchQA()

        question = "What is the main contribution of the paper?"
        result = qa.answer(question)

        mock_retriever.retrieve.assert_called_once_with(
            question, top_k=5
        )
        mock_llm.generate.assert_not_called()

        self.assertEqual(
            result,
            {
                "answer": INSUFFICIENT_EVIDENCE_RESPONSE,
                "citations": [],
                "insufficient_evidence": True,
                "citation_errors": [],
            },
        )

    @patch("app.generation.qa.LLMService")
    @patch("app.generation.qa.PaperRetriever")
    def test_successful_retrieval_passes_evidence_and_maps_citation(
        self, mock_retriever_cls, mock_llm_cls
    ):
        mock_retriever = mock_retriever_cls.return_value
        mock_llm = mock_llm_cls.return_value

        passages = [
            {
                "chunk_id": "1706.03762_chunk_6",
                "text": "The Transformer relies entirely on self-attention.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "background",
                    "page": 2,
                },
                "distance": 0.41,
            },
            {
                "chunk_id": "1706.03762_chunk_7",
                "text": "We employ h = 8 parallel attention layers, or heads.",
                "metadata": {
                    "paper_id": "1706.03762",
                    "section": "model_architecture",
                    "page": 5,
                },
                "distance": 0.48,
            },
        ]

        mock_retriever.retrieve.return_value = passages

        expected_answer = (
            "The Transformer relies entirely on self-attention [E1]."
        )

        mock_llm.generate.return_value = expected_answer

        qa = ResearchQA()

        question = "How does the Transformer compute representations?"
        result = qa.answer(question)

        mock_retriever.retrieve.assert_called_once_with(
            question, top_k=5
        )
        mock_llm.generate.assert_called_once()

        system_prompt, user_prompt = mock_llm.generate.call_args[0]

        self.assertEqual(system_prompt, QA_SYSTEM_PROMPT)
        self.assertIn(question, user_prompt)

        
        for passage in passages:
            self.assertIn(passage["text"], user_prompt)

        self.assertIn("[E1]", user_prompt)
        self.assertIn("[E2]", user_prompt)

       
        self.assertEqual(result["answer"], expected_answer)

       
        self.assertEqual(
            result["citations"],
            [
                {
                    "evidence_id": "E1",
                    "paper_id": "1706.03762",
                    "section": "background",
                    "page": 2,
                    "chunk_id": "1706.03762_chunk_6",
                }
            ],
        )

        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(result["citation_errors"], [])


    @patch("app.generation.qa.LLMService")
    @patch("app.generation.qa.PaperRetriever")
    def test_unknown_evidence_id_returns_insufficient_evidence(
        self, mock_retriever_cls, mock_llm_cls
    ):
        mock_retriever = mock_retriever_cls.return_value
        mock_llm = mock_llm_cls.return_value

        mock_retriever.retrieve.return_value = [{
            "chunk_id": "1706.03762_chunk_6",
            "text": "Multi-head attention uses parallel attention heads.",
            "metadata": {
                "paper_id": "1706.03762",
                "section": "model_architecture",
                "page": 4,
            },
            "distance": 0.25,
        }]

        mock_llm.generate.return_value = (
            "Multi-head attention uses parallel heads [E9]."
        )

        qa = ResearchQA()
        result = qa.answer("What is multi-head attention?")

        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["citations"], [])
        self.assertTrue(result["citation_errors"])
        self.assertIn("E9", result["citation_errors"][0])

    @patch("app.generation.qa.LLMService")
    @patch("app.generation.qa.PaperRetriever")
    def test_answer_without_citation_is_rejected(
        self, mock_retriever_cls, mock_llm_cls
    ):
        mock_retriever = mock_retriever_cls.return_value
        mock_llm = mock_llm_cls.return_value

        mock_retriever.retrieve.return_value = [{
            "chunk_id": "1706.03762_chunk_6",
            "text": "Multi-head attention uses parallel attention heads.",
            "metadata": {
                "paper_id": "1706.03762",
                "section": "model_architecture",
                "page": 4,
            },
            "distance": 0.25,
        }]

        mock_llm.generate.return_value = (
            "Multi-head attention uses several parallel heads."
        )

        qa = ResearchQA()
        result = qa.answer("What is multi-head attention?")

        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["citations"], [])
        self.assertTrue(result["citation_errors"])

    @patch("app.generation.qa.LLMService")
    @patch("app.generation.qa.PaperRetriever")
    def test_duplicate_evidence_references_are_deduplicated(
        self, mock_retriever_cls, mock_llm_cls
    ):
        mock_retriever = mock_retriever_cls.return_value
        mock_llm = mock_llm_cls.return_value

        mock_retriever.retrieve.return_value = [{
            "chunk_id": "1706.03762_chunk_6",
            "text": "Multi-head attention uses parallel attention heads.",
            "metadata": {
                "paper_id": "1706.03762",
                "section": "model_architecture",
                "page": 4,
            },
            "distance": 0.25,
        }]

        mock_llm.generate.return_value = (
            "Multi-head attention uses parallel heads [E1]. "
            "These heads operate simultaneously [E1]."
        )

        qa = ResearchQA()
        result = qa.answer("What is multi-head attention?")

        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(len(result["citations"]), 1)
        self.assertEqual(
            result["citations"][0]["evidence_id"], "E1"
        )
        self.assertEqual(result["citation_errors"], [])

if __name__ == "__main__":
    unittest.main()