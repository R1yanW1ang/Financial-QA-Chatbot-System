from collections.abc import Awaitable, Callable

from app.messaging.events import DocumentChangeEvent

EventHandler = Callable[[DocumentChangeEvent], Awaitable[None]]


class RabbitMQPublisher:
    def __init__(self, rabbitmq_url: str, queue_name: str) -> None:
        self._rabbitmq_url = rabbitmq_url
        self._queue_name = queue_name

    async def publish_document_event(self, event: DocumentChangeEvent) -> None:
        try:
            import aio_pika
        except ModuleNotFoundError as exc:
            raise RuntimeError("The aio-pika package is required for RabbitMQ publishing.") from exc

        connection = await aio_pika.connect_robust(self._rabbitmq_url)
        async with connection:
            channel = await connection.channel()
            queue = await channel.declare_queue(self._queue_name, durable=True)
            message = aio_pika.Message(
                event.model_dump_json().encode("utf-8"),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
            )
            await channel.default_exchange.publish(message, routing_key=queue.name)


class RabbitMQConsumer:
    def __init__(self, rabbitmq_url: str, queue_name: str) -> None:
        self._rabbitmq_url = rabbitmq_url
        self._queue_name = queue_name

    async def consume_document_events(self, handler: EventHandler) -> None:
        try:
            import aio_pika
        except ModuleNotFoundError as exc:
            raise RuntimeError("The aio-pika package is required for RabbitMQ consuming.") from exc

        connection = await aio_pika.connect_robust(self._rabbitmq_url)
        async with connection:
            channel = await connection.channel()
            await channel.set_qos(prefetch_count=10)
            queue = await channel.declare_queue(self._queue_name, durable=True)

            async with queue.iterator() as queue_iter:
                async for message in queue_iter:
                    async with message.process():
                        event = DocumentChangeEvent.model_validate_json(message.body)
                        await handler(event)
