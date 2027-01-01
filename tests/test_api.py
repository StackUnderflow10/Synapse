import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.api import app
from app.generation.prompts import INSUFFICIENT_EVIDENCE_RESPONSE
from app.schemas.answer import QAResponse


class TestSynapseAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_endpoint_respects_feature_flag(self):
        with patch.dict(os.environ, {"SYNAPSE_STRUCTURED_QA_ENABLED": "false"}):
            resp = self.client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json(), {"status": "ok", "structured_qa_enabled": False})

        with patch.dict(os.environ, {"SYNAPSE_STRUCTURED_QA_ENABLED": "true"}):
            resp = self.client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json(), {"status": "ok", "structured_qa_enabled": True})

    @patch("app.api._list_indexed_papers")
    def test_papers_endpoint_returns_indexed_papers(self, mock_list):
        mock_list.return_value = [
            {
                "paper_id": "1706.03762",
                "chunk_count": 20,
                "sections": ["attention", "model_architecture"],
                "page_count": 11,
            }
        ]
        resp = self.client.get("/api/papers")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(len(body["papers"]), 1)
        self.assertEqual(body["papers"][0]["paper_id"], "1706.03762")

    @patch("app.api._ingest_arxiv_v2")
    def test_ingest_arxiv_json_endpoint(self, mock_ingest):
        mock_ingest.return_value = ("1706.03762", 18)
        resp = self.client.post("/api/ingest", json={"paper_id": "1706.03762"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json(),
            {"paper_id": "1706.03762", "chunks_indexed": 18, "status": "ok"},
        )

    @patch("app.api.get_retriever")
    @patch("app.api.ResearchQA")
    def test_qa_answerable_and_insufficient_evidence(self, mock_qa_cls, mock_get_ret):
        mock_get_ret.return_value = MagicMock()
        mock_qa = mock_qa_cls.return_value
        mock_qa.answer.return_value = {
            "answer": "The encoder has 6 identical layers [E1].",
            "citations": [
                {
                    "evidence_id": "E1",
                    "paper_id": "1706.03762",
                    "section": "model_architecture",
                    "page": 3,
                    "chunk_id": "1706.03762_chunk_5",
                }
            ],
            "insufficient_evidence": False,
            "citation_errors": [],
        }

        with patch.dict(os.environ, {"SYNAPSE_STRUCTURED_QA_ENABLED": "false"}):
            resp = self.client.post("/api/qa", json={"question": "How many encoder layers?"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["mode"], "legacy")
        self.assertFalse(body["insufficient_evidence"])
        self.assertIsNotNone(body["latency_ms"])
        QAResponse.model_validate({k: body[k] for k in ("answer", "citations", "insufficient_evidence", "citation_errors")})

        # Override structured_qa=True
        mock_qa.answer.return_value = {
            "answer": INSUFFICIENT_EVIDENCE_RESPONSE,
            "citations": [],
            "insufficient_evidence": True,
            "citation_errors": ["RoPE not found"],
        }
        resp2 = self.client.post(
            "/api/qa",
            json={"question": "Does it use RoPE?", "paper_id": "1706.03762", "structured_qa": True},
        )
        self.assertEqual(resp2.status_code, 200)
        body2 = resp2.json()
        self.assertEqual(body2["mode"], "structured")
        self.assertTrue(body2["insufficient_evidence"])
        self.assertEqual(body2["citations"], [])

    @patch("app.api.get_retriever")
    @patch("app.api.ResearchQA")
    def test_qa_fails_closed_on_runtime_exception(self, mock_qa_cls, mock_get_ret):
        mock_get_ret.return_value = MagicMock()
        mock_qa_cls.return_value.answer.side_effect = RuntimeError("Ollama unreachable")

        resp = self.client.post("/api/qa", json={"question": "Any question?"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["answer"], INSUFFICIENT_EVIDENCE_RESPONSE)
        self.assertEqual(body["citations"], [])
        self.assertIn("Ollama unreachable", body["citation_errors"][0])


if __name__ == "__main__":
    unittest.main()
