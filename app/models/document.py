from datetime import datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class SourceType(StrEnum):
    SEC_FILING = "sec_filing"
    NEWS = "news"


class DocumentCreate(BaseModel):
    source_type: SourceType
    company_ticker: str = Field(min_length=1, max_length=12)
    title: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1)
    published_at: datetime
    url: HttpUrl | None = None

    @field_validator("company_ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


class DocumentRead(DocumentCreate):
    id: str
    ingested_at: datetime

    model_config = ConfigDict(from_attributes=True)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
