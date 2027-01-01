import re

from app.config import is_structured_qa_enabled
from app.retrieval.retriever import PaperRetriever
from app.generation.llm import LLMService
from app.generation.prompts import (
    QA_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_RESPONSE,
)
from app.generation.structured_qa import run_structured_qa_pipeline
from app.schemas.answer import Citation, QAResponse


class ResearchQA:

    def __init__(self, retriever=None, llm=None, structured_qa_enabled: bool | None = None):

        self.retriever = (
            retriever if retriever is not None else PaperRetriever()
        )

        self.llm = (
            llm if llm is not None else LLMService()
        )

        self.structured_qa_enabled = structured_qa_enabled

    def _insufficient_response(self, errors=None):

        return QAResponse(
            answer=INSUFFICIENT_EVIDENCE_RESPONSE,
            citations=[],
            insufficient_evidence=True,
            citation_errors=errors or [],
        ).model_dump()

    def answer(self, question):

        # 1. Retrieve relevant passages
        passages = self.retriever.retrieve(
            question,
            top_k=5
        )

        if not passages:
            return self._insufficient_response()

        enabled = (
            self.structured_qa_enabled
            if self.structured_qa_enabled is not None
            else is_structured_qa_enabled()
        )
        if enabled:
            return run_structured_qa_pipeline(question, passages, self.llm)

        # 2. Construct evidence blocks and mapping
        evidence_blocks = []
        evidence_map = {}

        for index, passage in enumerate(passages, start=1):

            evidence_id = f"E{index}"

            metadata = passage["metadata"]
            chunk_id = passage.get("chunk_id")

            # A source must have a stable identifier
            if not chunk_id:
                return self._insufficient_response([
                    f"Retrieved passage {evidence_id} has no chunk ID."
                ])

            evidence_map[evidence_id] = {
                "chunk_id": chunk_id,
                "metadata": metadata,
            }

            evidence_blocks.append(
                f"""
[{evidence_id}]
Paper ID: {metadata['paper_id']}
Section: {metadata['section']}
Page: {metadata['page']}

Evidence:
{passage['text']}
"""
            )

        # 3. Construct user prompt
        user_prompt = f"""
QUESTION:
{question}

AVAILABLE EVIDENCE:

{"".join(evidence_blocks)}

Answer using only the supplied evidence.
"""

        # 4. Generate answer
        generated_answer = self.llm.generate(
            QA_SYSTEM_PROMPT,
            user_prompt
        )

        answer = generated_answer.strip()

        # 5. Handle explicit model abstention
        if answer == INSUFFICIENT_EVIDENCE_RESPONSE:
            return self._insufficient_response()

        # 6. Extract evidence references
        references = re.findall(
            r"\[E(\d+)\]",
            answer
        )

        if not references:
            return self._insufficient_response([
                "The generated answer did not reference any evidence."
            ])

        # 7. Validate references and preserve their order
        used_evidence = []
        citation_errors = []

        for reference in references:

            evidence_id = f"E{reference}"

            if evidence_id not in evidence_map:

                citation_errors.append(
                    f"Unknown evidence reference [{evidence_id}]."
                )

            elif evidence_id not in used_evidence:

                used_evidence.append(evidence_id)

        # 8. Reject answers containing invalid references
        if citation_errors:
            return self._insufficient_response(citation_errors)

        # 9. Resolve valid references into actual source citations
        citations = []

        for evidence_id in used_evidence:

            source = evidence_map[evidence_id]
            metadata = source["metadata"]

            citation = Citation(
                evidence_id=evidence_id,
                paper_id=metadata["paper_id"],
                section=metadata["section"],
                page=metadata["page"],
                chunk_id=source["chunk_id"],
            )

            citations.append(citation)

        # 10. Return structured response
        response = QAResponse(
            answer=answer,
            citations=citations,
            insufficient_evidence=False,
            citation_errors=[],
        )

        return response.model_dump()