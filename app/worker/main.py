import asyncio

from app.core.config import get_settings
from app.messaging.events import DocumentChangeEvent
from app.messaging.rabbitmq import RabbitMQConsumer


async def handle_document_event(event: DocumentChangeEvent) -> None:
    print(
        "worker_received_document_event "
        f"operation={event.operation_type} document_id={event.document_id} "
        f"source_type={event.source_type} ticker={event.company_ticker} title={event.title}"
    )


async def async_main() -> None:
    settings = get_settings()
    consumer = RabbitMQConsumer(settings.rabbitmq_url, settings.rabbitmq_document_events_queue)
    await consumer.consume_document_events(handle_document_event)


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
