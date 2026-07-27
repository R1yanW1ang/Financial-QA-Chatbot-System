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
    accession_number: str | None = None
    filing_period: str | None = None
    section: str | None = None
    pages: list[int] | None = None
    chunk_type: str | None = None


class AskResponse(BaseModel):
    answer: str