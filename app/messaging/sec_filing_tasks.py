from datetime import datetime, timezone

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SecFilingTask(BaseModel):
    filing_id: str = Field(min_length=1)
    accession_number: str = Field(min_length=1)
    company_ticker: str = Field(min_length=1)
    occurred_at: datetime = Field(default_factory=utc_now)
