import asyncio

from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
from app.messaging.sec_filing_queue import RabbitMQSecFilingTaskConsumer
from app.messaging.sec_filing_tasks import SecFilingTask
from app.processing.filing_pipeline import SecFilingProcessingPipeline
from app.repositories.sec_filing_repository import MongoSecFilingRepository
from app.storage.minio_store import MinioObjectStore


async def handle_sec_filing_task(task: SecFilingTask, processor: SecFilingProcessingPipeline) -> None:
    print(
        "worker_received_sec_filing_task "
        f"filing_id={task.filing_id} accession_number={task.accession_number} ticker={task.company_ticker}"
    )
    await processor.process(task.filing_id)


async def async_main() -> None:
    settings = get_settings()
    mongo_client = create_mongo_client(settings)
    processor: SecFilingProcessingPipeline | None = None
    try:
        database = get_database(mongo_client, settings)
        repository = MongoSecFilingRepository(database, settings.mongodb_sec_filings_collection)
        await repository.ensure_indexes()
        object_store = MinioObjectStore(
            endpoint_url=settings.minio_endpoint_url,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            bucket_name=settings.minio_bucket_name,
            secure=settings.minio_secure,
        )
        processor = SecFilingProcessingPipeline(
            settings=settings,
            repository=repository,
            object_store=object_store,
        )
        consumer = RabbitMQSecFilingTaskConsumer(settings.rabbitmq_url, settings.rabbitmq_sec_filing_tasks_queue)
        await consumer.consume(lambda task: handle_sec_filing_task(task, processor))
    finally:
        if processor is not None:
            await processor.close()
        mongo_client.close()


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()

