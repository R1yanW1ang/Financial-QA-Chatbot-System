import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
from app.ingestion.edgar import EdgarClient, EdgarFiling, infer_quarter
from app.messaging.sec_filing_queue import RabbitMQSecFilingTaskPublisher
from app.messaging.sec_filing_tasks import SecFilingTask
from app.models.sec_filing import SecFilingCreate
from app.repositories.sec_filing_repository import MongoSecFilingRepository
from app.storage.minio_store import MinioObjectStore


RAW_CONTENT_TYPE = "text/html; charset=utf-8"


def raw_object_name(filing: EdgarFiling) -> str:
    suffix = Path(filing.primary_document).suffix or ".htm"
    return (
        f"sec-filings/{filing.company_ticker}/{filing.filing_year}/"
        f"{filing.accession_number}/raw{suffix}"
    )


async def fetch_new_filings(args: argparse.Namespace) -> None:
    settings = get_settings()
    edgar = EdgarClient(settings.sec_user_agent)
    store = MinioObjectStore(
        endpoint_url=settings.minio_endpoint_url,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        bucket_name=settings.minio_bucket_name,
        secure=settings.minio_secure,
    )
    publisher = RabbitMQSecFilingTaskPublisher(
        settings.rabbitmq_url,
        settings.rabbitmq_sec_filing_tasks_queue,
    )
    mongo_client = create_mongo_client(settings)

    try:
        database = get_database(mongo_client, settings)
        repository = MongoSecFilingRepository(database, settings.mongodb_sec_filings_collection)
        await repository.ensure_indexes()

        filings = await edgar.list_recent_filings(
            cik=args.cik or settings.sec_company_cik,
            company_ticker=args.ticker or settings.sec_company_ticker,
            company_name=args.company_name or settings.sec_company_name,
            form_type=args.form_type or settings.sec_target_form_type,
            target_year=args.year or settings.sec_target_year,
        )
        print(f"matched_filings={len(filings)}")

        inserted_count = 0
        skipped_count = 0
        published_count = 0
        for filing in filings:
            existing = await repository.get_by_accession_number(filing.accession_number)
            if existing is not None:
                skipped_count += 1
                print(f"skip_existing accession_number={filing.accession_number} id={existing.id}")
                continue

            raw_bytes = await edgar.download_filing(filing)
            raw_s3_url = store.upload_bytes(
                object_name=raw_object_name(filing),
                data=raw_bytes,
                content_type=RAW_CONTENT_TYPE,
            )
            created, inserted = await repository.create_if_absent(
                SecFilingCreate(
                    accession_number=filing.accession_number,
                    company_ticker=filing.company_ticker,
                    company_name=filing.company_name,
                    cik=filing.cik,
                    form_type=filing.form_type,
                    filing_year=filing.filing_year,
                    filing_period=infer_quarter(filing.report_date, filing.filing_date),
                    filing_date=filing.filing_date,
                    report_date=filing.report_date,
                    edgar_url=filing.edgar_url,
                    raw_s3_url=raw_s3_url,
                )
            )
            if not inserted:
                skipped_count += 1
                print(f"skip_race_existing accession_number={filing.accession_number} id={created.id}")
                continue

            inserted_count += 1
            await publisher.publish(
                SecFilingTask(
                    filing_id=created.id,
                    accession_number=created.accession_number,
                    company_ticker=created.company_ticker,
                )
            )
            published_count += 1
            print(f"queued accession_number={created.accession_number} id={created.id} raw_s3_url={raw_s3_url}")

        print(f"inserted={inserted_count}")
        print(f"skipped={skipped_count}")
        print(f"published={published_count}")
    finally:
        mongo_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch new SEC filings from EDGAR and queue processing tasks.")
    parser.add_argument("--ticker", default=None)
    parser.add_argument("--company-name", default=None)
    parser.add_argument("--cik", default=None)
    parser.add_argument("--form-type", default=None)
    parser.add_argument("--year", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(fetch_new_filings(args))


if __name__ == "__main__":
    main()


