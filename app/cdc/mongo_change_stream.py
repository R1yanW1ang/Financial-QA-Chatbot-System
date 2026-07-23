import argparse
import asyncio
from typing import TYPE_CHECKING, Any, Protocol

from app.messaging.events import DocumentChangeEvent, document_change_event_from_mongo

if TYPE_CHECKING:
    from motor.motor_asyncio import AsyncIOMotorCollection
else:
    AsyncIOMotorCollection = Any


class DocumentEventPublisher(Protocol):
    async def publish_document_event(self, event: DocumentChangeEvent) -> None:
        ...


async def watch_document_changes(
    collection: AsyncIOMotorCollection,
    publisher: DocumentEventPublisher,
) -> None:
    pipeline = [{"$match": {"operationType": {"$in": ["insert", "update", "replace"]}}}]
    async with collection.watch(pipeline, full_document="updateLookup") as change_stream:
        async for change in change_stream:
            event = document_change_event_from_mongo(change)
            await publisher.publish_document_event(event)
            print(
                "published_document_event "
                f"operation={event.operation_type} document_id={event.document_id} "
                f"ticker={event.company_ticker}"
            )


async def async_main() -> None:
    raise RuntimeError(
        "MongoDB CDC publishing is deprecated. Use scripts/fetch_edgar.py to publish sec_filing_tasks."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Deprecated MongoDB CDC publisher.")
    parser.parse_args()
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
