import argparse
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel, Field, HttpUrl

from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
from app.models.document import DocumentCreate, DocumentRead, SourceType
from app.repositories.document_repository import DocumentRepository
from app.repositories.in_memory_document_repository import InMemoryDocumentRepository
from app.repositories.mongo_document_repository import MongoDocumentRepository

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOCK_SEC_FILINGS_PATH = PROJECT_ROOT / "data" / "mock_sec_filings.json"


class MockSecFiling(BaseModel):
    ticker: str = Field(min_length=1, max_length=12)
    company_name: str = Field(min_length=1)
    form_type: str = Field(min_length=1)
    accession_number: str = Field(min_length=1)
    filing_date: str
    url: HttpUrl
    content: str = Field(min_length=1)


class SecFilingIngestionResult(BaseModel):
    inserted: list[DocumentRead]
    skipped_tickers: list[MockSecFiling]


def load_mock_sec_filings(path: Path) -> list[MockSecFiling]:
    raw_filings = json.loads(path.read_text(encoding="utf-8"))
    return [MockSecFiling.model_validate(filing) for filing in raw_filings]


def sec_filing_to_document(filing: MockSecFiling) -> DocumentCreate:
    ticker = filing.ticker.strip().upper()
    return DocumentCreate(
        source_type=SourceType.SEC_FILING,
        company_ticker=ticker,
        title=f"{ticker} {filing.form_type} {filing.accession_number}",
        content=(
            f"Company: {filing.company_name}\n"
            f"Ticker: {ticker}\n"
            f"Form type: {filing.form_type}\n"
            f"Accession number: {filing.accession_number}\n\n"
            f"{filing.content}"
        ),
        published_at=filing.filing_date,
        url=filing.url,
    )


async def ingest_mock_sec_filings(
    repository: DocumentRepository,
    filings_path: Path = DEFAULT_MOCK_SEC_FILINGS_PATH,
    tickers: set[str] | None = None,
) -> SecFilingIngestionResult:
    allowed_tickers = {ticker.strip().upper() for ticker in tickers} if tickers else None
    filings = load_mock_sec_filings(filings_path)
    inserted: list[DocumentRead] = []
    skipped_tickers: list[MockSecFiling] = []

    for filing in filings:
        ticker = filing.ticker.strip().upper()
        if allowed_tickers is not None and ticker not in allowed_tickers:
            skipped_tickers.append(filing)
            continue
        inserted.append(await repository.create(sec_filing_to_document(filing)))

    return SecFilingIngestionResult(inserted=inserted, skipped_tickers=skipped_tickers)


def build_repository() -> tuple[DocumentRepository, object | None, str]:
    settings = get_settings()
    try:
        mongo_client = create_mongo_client(settings)
        database = get_database(mongo_client, settings)
        return MongoDocumentRepository(database), mongo_client, "mongodb"
    except RuntimeError:
        return InMemoryDocumentRepository(), None, "memory"


async def async_main(filings_path: Path, tickers: list[str] | None) -> None:
    repository, mongo_client, backend = build_repository()
    try:
        result = await ingest_mock_sec_filings(
            repository,
            filings_path=filings_path,
            tickers=set(tickers) if tickers else None,
        )
        print(f"storage_backend={backend}")
        print(f"inserted={len(result.inserted)}")
        print(f"skipped_tickers={len(result.skipped_tickers)}")
        for document in result.inserted:
            print(f"- {document.company_ticker}: {document.title} ({document.published_at.isoformat()})")
    finally:
        if mongo_client is not None:
            mongo_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local mock SEC filing JSON.")
    parser.add_argument("--filings-path", type=Path, default=DEFAULT_MOCK_SEC_FILINGS_PATH)
    parser.add_argument("--ticker", action="append", dest="tickers", help="Ticker to ingest. Repeat for multiple tickers.")
    args = parser.parse_args()
    asyncio.run(async_main(args.filings_path, args.tickers))


if __name__ == "__main__":
    main()
