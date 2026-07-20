import argparse
import asyncio
from typing import TYPE_CHECKING, Any, Protocol

from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
from app.messaging.events import DocumentChangeEvent, document_change_event_from_mongo
from app.messaging.rabbitmq import RabbitMQPublisher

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
    settings = get_settings()
    mongo_client = create_mongo_client(settings)
    try:
        database = get_database(mongo_client, settings)
        publisher = RabbitMQPublisher(settings.rabbitmq_url, settings.rabbitmq_document_events_queue)
        await watch_document_changes(database["documents"], publisher)
    finally:
        mongo_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish MongoDB document change events to RabbitMQ.")
    parser.parse_args()
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
