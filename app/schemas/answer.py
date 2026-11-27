from pydantic import BaseModel, ConfigDict, Field


class Citation(BaseModel):
    """A source passage used in the generated answer."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(pattern=r"^E[1-9]\d*$")
    paper_id: str
    section: str
    page: int = Field(ge=1)
    chunk_id: str


class QAResponse(BaseModel):
    """Structured response returned by ResearchQA."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    insufficient_evidence: bool = False
    citation_errors: list[str] = Field(default_factory=list)