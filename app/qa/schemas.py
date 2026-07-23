from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    company_ticker: str | None = Field(default=None, min_length=1, max_length=12)


class RetrievedChunk(BaseModel):
    document_id: str
    chunk_index: int
    text: str
    source_type: str
    company_ticker: str
    title: str
    url: str | None = None
    published_at: str
    score: float


class Citation(BaseModel):
    citation_id: int
    document_id: str
    chunk_index: int
    source_type: str
    company_ticker: str
    title: str
    url: str | None = None
    published_at: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    source_types: list[str]
    confidence: str
    expanded_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
