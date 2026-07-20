from datetime import datetime, timezone
from typing import Any

import pytest

from app.cdc.mongo_change_stream import watch_document_changes
from app.messaging.events import document_change_event_from_mongo
from app.worker.main import handle_document_event


class FakeClusterTime:
    def as_datetime(self) -> datetime:
        return datetime(2026, 7, 20, 12, 0, tzinfo=timezone.utc)


class FakePublisher:
    def __init__(self) -> None:
        self.events = []

    async def publish_document_event(self, event: Any) -> None:
        self.events.append(event)


class FakeChangeStream:
    def __init__(self, changes: list[dict[str, Any]]) -> None:
        self._changes = changes
        self._index = 0

    async def __aenter__(self) -> "FakeChangeStream":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def __aiter__(self) -> "FakeChangeStream":
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._index >= len(self._changes):
            raise StopAsyncIteration
        change = self._changes[self._index]
        self._index += 1
        return change


class FakeCollection:
    def __init__(self, changes: list[dict[str, Any]]) -> None:
        self.changes = changes
        self.pipeline = None
        self.full_document = None

    def watch(self, pipeline: list[dict[str, Any]], full_document: str) -> FakeChangeStream:
        self.pipeline = pipeline
        self.full_document = full_document
        return FakeChangeStream(self.changes)


def test_document_change_event_from_mongo_extracts_document_metadata() -> None:
    event = document_change_event_from_mongo(
        {
            "operationType": "insert",
            "clusterTime": FakeClusterTime(),
            "fullDocument": {
                "_id": "doc-1",
                "source_type": "sec_filing",
                "company_ticker": "AAPL",
                "title": "AAPL 10-K 0000320193-25-000079",
            },
        }
    )

    assert event.operation_type == "insert"
    assert event.document_id == "doc-1"
    assert event.source_type == "sec_filing"
    assert event.company_ticker == "AAPL"
    assert event.occurred_at == datetime(2026, 7, 20, 12, 0, tzinfo=timezone.utc)


def test_document_change_event_from_mongo_uses_document_key_when_full_document_missing() -> None:
    event = document_change_event_from_mongo(
        {
            "operationType": "update",
            "clusterTime": FakeClusterTime(),
            "documentKey": {"_id": "doc-2"},
        }
    )

    assert event.operation_type == "update"
    assert event.document_id == "doc-2"
    assert event.source_type is None


@pytest.mark.asyncio
async def test_watch_document_changes_publishes_events_from_change_stream() -> None:
    collection = FakeCollection(
        [
            {
                "operationType": "insert",
                "clusterTime": FakeClusterTime(),
                "fullDocument": {
                    "_id": "doc-3",
                    "source_type": "news",
                    "company_ticker": "MSFT",
                    "title": "Microsoft highlights Azure demand",
                },
            }
        ]
    )
    publisher = FakePublisher()

    await watch_document_changes(collection, publisher)

    assert collection.full_document == "updateLookup"
    assert collection.pipeline == [{"$match": {"operationType": {"$in": ["insert", "update", "replace"]}}}]
    assert len(publisher.events) == 1
    assert publisher.events[0].document_id == "doc-3"
    assert publisher.events[0].company_ticker == "MSFT"


@pytest.mark.asyncio
async def test_worker_handler_prints_received_event(capsys: pytest.CaptureFixture[str]) -> None:
    event = document_change_event_from_mongo(
        {
            "operationType": "insert",
            "clusterTime": FakeClusterTime(),
            "fullDocument": {"_id": "doc-4", "source_type": "news", "company_ticker": "AAPL", "title": "Apple news"},
        }
    )

    await handle_document_event(event)

    captured = capsys.readouterr()
    assert "worker_received_document_event" in captured.out
    assert "document_id=doc-4" in captured.out
    assert "ticker=AAPL" in captured.out
