import json
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import is_structured_qa_enabled
from app.generation.llm import LLMServiceError
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE, QA_SYSTEM_PROMPT
from app.generation.qa import ResearchQA
from app.schemas.answer import QAResponse


def _sample_passages():
    return [
        {
            "chunk_id": "1706.03762_v2_chunk_1",
            "text": "The encoder is composed of a stack of N = 6 identical layers.\x00",
            "metadata": {"paper_id": "1706.03762", "section": "model_architecture", "page": 3},
        },
        {
            "chunk_id": "1706.03762_v2_chunk_2",
            "text": "We employ h = 8 parallel attention layers, or heads.",
            "metadata": {"paper_id": "1706.03762", "section": "attention", "page": 4},
        },
    ]


class TestStructuredQAIntegration(unittest.TestCase):
    def test_feature_flag_disabled_by_default_preserves_old_path(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SYNAPSE_STRUCTURED_QA_ENABLED", None)
            self.assertFalse(is_structured_qa_enabled())

        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = _sample_passages()
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "The encoder has 6 layers [E1]."

        qa = ResearchQA(retriever=mock_ret, llm=mock_llm)
        res = qa.answer("How many encoder layers?")

        # Single LLM call with QA_SYSTEM_PROMPT (no format= kwarg)
        mock_llm.generate.assert_called_once()
        self.assertEqual(mock_llm.generate.call_args[0][0], QA_SYSTEM_PROMPT)
        self.assertFalse(res["insufficient_evidence"])
        self.assertEqual(res["answer"], "The encoder has 6 layers [E1].")
        self.assertEqual(res["citations"][0]["chunk_id"], "1706.03762_v2_chunk_1")
        QAResponse.model_validate(res)

    def test_feature_flag_enabled_valid_stage_a_and_programmatic_rendering(self):
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = _sample_passages()
        mock_llm = MagicMock()
        stage_a_json = json.dumps({
            "required_facts": [{"fact_id": "F1", "description": "Number of encoder layers"}],
            "supported_facts": [{"fact_id": "F1", "evidence_id": "E1", "quote": "stack of N = 6 identical layers."}],
            "reason": None,
        })
        stage_b_json = json.dumps({
            "abstain": False,
            "abstention_reason": None,
            "claims": [{"claim_id": "C1", "statement": "The encoder uses 6 identical layers.", "evidence_ids": ["E1"], "confidence": "high"}],
        })
        mock_llm.generate.side_effect = [stage_a_json, stage_b_json]

        with patch.dict(os.environ, {"SYNAPSE_STRUCTURED_QA_ENABLED": "true"}):
            qa = ResearchQA(retriever=mock_ret, llm=mock_llm)
            res = qa.answer("How many encoder layers?")

        self.assertEqual(mock_llm.generate.call_count, 2)
        self.assertFalse(res["insufficient_evidence"])
        self.assertEqual(res["answer"], "The encoder uses 6 identical layers [E1].")
        self.assertEqual(len(res["citations"]), 1)
        self.assertEqual(res["citations"][0]["paper_id"], "1706.03762")
        self.assertEqual(res["citations"][0]["page"], 3)
        QAResponse.model_validate(res)

    def test_stage_a_rejects_insufficient_evidence_without_calling_stage_b(self):
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = _sample_passages()
        mock_llm = MagicMock()
        mock_llm.generate.return_value = json.dumps({
            "required_facts": [{"fact_id": "F1", "description": "ImageNet Top-1 accuracy"}],
            "supported_facts": [],
            "reason": "Not present.",
        })

        qa = ResearchQA(retriever=mock_ret, llm=mock_llm, structured_qa_enabled=True)
        res = qa.answer("What is ImageNet Top-1 accuracy?")

        mock_llm.generate.assert_called_once()
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertEqual(res["citations"], [])

    def test_stage_b_cannot_cite_unapproved_evidence_id(self):
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = _sample_passages()
        mock_llm = MagicMock()
        # Stage A approves ONLY E1
        stage_a = json.dumps({
            "required_facts": [{"fact_id": "F1", "description": "Encoder layers"}],
            "supported_facts": [{"fact_id": "F1", "evidence_id": "E1", "quote": "N = 6 identical layers"}],
            "reason": None,
        })
        # Stage B tries to cite E2 (which exists in retriever, but was NOT approved by Stage A)
        stage_b = json.dumps({
            "abstain": False,
            "abstention_reason": None,
            "claims": [{"claim_id": "C1", "statement": "There are 8 heads.", "evidence_ids": ["E2"], "confidence": "high"}],
        })
        mock_llm.generate.side_effect = [stage_a, stage_b]

        qa = ResearchQA(retriever=mock_ret, llm=mock_llm, structured_qa_enabled=True)
        res = qa.answer("How many encoder layers?")
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertIn("unapproved/unknown evidence_id E2", res["citation_errors"][0])

    def test_invalid_json_and_exceptions_fail_closed_never_fallback_freetext(self):
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = _sample_passages()
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "{not json"

        qa = ResearchQA(retriever=mock_ret, llm=mock_llm, structured_qa_enabled=True)
        res = qa.answer("Question?")
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        mock_llm.generate.assert_called_once()

        # Exception in Stage A fails closed cleanly
        mock_llm.generate.side_effect = RuntimeError("connection reset")
        res_exc = qa.answer("Question?")
        self.assertTrue(res_exc["insufficient_evidence"])
        self.assertEqual(res_exc["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertIn("Stage A LLM error", res_exc["citation_errors"][0])

    def test_stage_a_rejects_1706_q12_rope_entity_mismatch(self):
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = [
            {
                "chunk_id": "1706.03762_v2_chunk_10",
                "text": "We use learned and sinusoidal positional encodings for the tokens.",
                "metadata": {"paper_id": "1706.03762", "section": "positional_encoding", "page": 6},
            }
        ]
        mock_llm = MagicMock()
        mock_llm.generate.return_value = json.dumps({
            "required_facts": [{"fact_id": "F1", "description": "How RoPE compares to positional encodings"}],
            "supported_facts": [{"fact_id": "F1", "evidence_id": "E1", "quote": "learned and sinusoidal positional encodings"}],
            "reason": None,
        })

        qa = ResearchQA(retriever=mock_ret, llm=mock_llm, structured_qa_enabled=True)
        res = qa.answer("How does Rotary Position Embedding (RoPE) compare to absolute positional encodings?")

        mock_llm.generate.assert_called_once()
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertIn("RoPE", res["citation_errors"][0])

    def test_stage_a_rejects_question_entity_dropped_from_required_facts(self):
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = [
            {
                "chunk_id": "1706.03762_v2_chunk_10",
                "text": "We use learned and sinusoidal positional encodings for the tokens.",
                "metadata": {"paper_id": "1706.03762", "section": "positional_encoding", "page": 6},
            }
        ]
        mock_llm = MagicMock()
        # Stage A omits "RoPE" from required_facts to force a match
        mock_llm.generate.return_value = json.dumps({
            "required_facts": [{"fact_id": "F1", "description": "Positional encodings used"}],
            "supported_facts": [{"fact_id": "F1", "evidence_id": "E1", "quote": "sinusoidal positional encodings"}],
            "reason": None,
        })

        qa = ResearchQA(retriever=mock_ret, llm=mock_llm, structured_qa_enabled=True)
        res = qa.answer("Does the Transformer use RoPE?")

        mock_llm.generate.assert_called_once()
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertIn("Question entity/term mismatch", res["citation_errors"][0])

    def test_env_var_precedence_and_constructor_override(self):
        for val, expected in (("false", False), ("0", False), ("true", True), ("1", True)):
            with patch.dict(os.environ, {"SYNAPSE_STRUCTURED_QA_ENABLED": val}):
                self.assertEqual(is_structured_qa_enabled(), expected)

        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = _sample_passages()
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "Legacy answer [E1]."

        # Explicit constructor override=False wins over env="true"
        with patch.dict(os.environ, {"SYNAPSE_STRUCTURED_QA_ENABLED": "true"}):
            qa = ResearchQA(retriever=mock_ret, llm=mock_llm, structured_qa_enabled=False)
            res = qa.answer("How many encoder layers?")
        self.assertEqual(res["answer"], "Legacy answer [E1].")
        mock_llm.generate.assert_called_once()

    def test_fastapi_testclient_fail_closed_on_timeout_and_malformed_json(self):
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = _sample_passages()
        mock_llm = MagicMock()

        qa = ResearchQA(retriever=mock_ret, llm=mock_llm, structured_qa_enabled=True)
        api = FastAPI()

        @api.post("/qa", response_model=QAResponse)
        def ask(payload: dict):
            return qa.answer(payload["question"])

        client = TestClient(api)

        for side_effect in (LLMServiceError("Request timed out"), "{malformed json"):
            mock_llm.generate.reset_mock()
            if isinstance(side_effect, Exception):
                mock_llm.generate.side_effect = side_effect
            else:
                mock_llm.generate.side_effect = None
                mock_llm.generate.return_value = side_effect
            resp = client.post("/qa", json={"question": "How many encoder layers?"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["insufficient_evidence"])
            self.assertEqual(body["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
            self.assertEqual(body["citations"], [])
            QAResponse.model_validate(body)


if __name__ == "__main__":
    unittest.main()
