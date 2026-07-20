from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class DocumentChangeEvent(BaseModel):
    operation_type: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source_type: str | None = None
    company_ticker: str | None = None
    title: str | None = None
    occurred_at: datetime


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def serialize_mongo_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: serialize_mongo_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [serialize_mongo_value(item) for item in value]
    return str(value) if value.__class__.__name__ == "ObjectId" else value


def document_change_event_from_mongo(change: dict[str, Any]) -> DocumentChangeEvent:
    full_document = change.get("fullDocument") or {}
    document_key = change.get("documentKey") or {}
    document_id = full_document.get("_id") or document_key.get("_id")
    if document_id is None:
        raise ValueError("MongoDB change event did not include a document id.")

    cluster_time = change.get("clusterTime")
    occurred_at = getattr(cluster_time, "as_datetime", lambda: utc_now())()

    return DocumentChangeEvent(
        operation_type=str(change["operationType"]),
        document_id=str(document_id),
        source_type=full_document.get("source_type"),
        company_ticker=full_document.get("company_ticker"),
        title=full_document.get("title"),
        occurred_at=occurred_at,
    )
