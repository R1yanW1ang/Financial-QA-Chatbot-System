from datetime import date, datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class FilingProcessingStatus(StrEnum):
    PENDING = "pending"
    DOWNLOADING = "downloading"
    PARSING = "parsing"
    EMBEDDING = "embedding"
    COMPLETED = "completed"
    FAILED = "failed"


class SecFilingCreate(BaseModel):
    accession_number: str = Field(min_length=1)
    company_ticker: str = Field(min_length=1, max_length=12)
    company_name: str = Field(min_length=1)
    cik: str = Field(min_length=1)
    form_type: str = Field(min_length=1)
    filing_year: int
    filing_period: str = Field(min_length=1)
    filing_date: date
    report_date: date | None = None
    edgar_url: HttpUrl
    raw_s3_url: str = Field(min_length=1)
    items_s3_url: str | None = None
    status: FilingProcessingStatus = FilingProcessingStatus.PENDING
    retry_count: int = 0
    last_error: str | None = None

    @field_validator("company_ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("cik")
    @classmethod
    def normalize_cik(cls, value: str) -> str:
        return value.strip().zfill(10)


class SecFilingRead(SecFilingCreate):
    id: str
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
