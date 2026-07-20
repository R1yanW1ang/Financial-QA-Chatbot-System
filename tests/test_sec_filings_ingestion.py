import json
from pathlib import Path

import pytest

from app.ingestion.sec_filings_mock import ingest_mock_sec_filings, load_mock_sec_filings, sec_filing_to_document
from app.repositories.in_memory_document_repository import InMemoryDocumentRepository


@pytest.fixture
def mock_sec_filings_path(tmp_path: Path) -> Path:
    path = tmp_path / "mock_sec_filings.json"
    path.write_text(json.dumps([
        {
            "ticker": "aapl",
            "company_name": "Apple Inc.",
            "form_type": "10-K",
            "accession_number": "0000320193-25-000079",
            "filing_date": "2025-11-01T00:00:00Z",
            "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm",
            "content": "Apple annual filing content."
        },
        {
            "ticker": "MSFT",
            "company_name": "Microsoft Corporation",
            "form_type": "10-Q",
            "accession_number": "0000789019-26-000011",
            "filing_date": "2026-01-28T00:00:00Z",
            "url": "https://www.sec.gov/Archives/edgar/data/789019/000078901926000011/msft-20251231.htm",
            "content": "Microsoft quarterly filing content."
        }
    ]), encoding="utf-8")
    return path


def test_sec_filing_to_document_sets_sec_source_and_metadata(mock_sec_filings_path: Path) -> None:
    filing = load_mock_sec_filings(mock_sec_filings_path)[0]
    document = sec_filing_to_document(filing)

    assert document.source_type == "sec_filing"
    assert document.company_ticker == "AAPL"
    assert document.title == "AAPL 10-K 0000320193-25-000079"
    assert str(document.url) == "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm"
    assert "Form type: 10-K" in document.content
    assert "Accession number: 0000320193-25-000079" in document.content


@pytest.mark.asyncio
async def test_ingest_mock_sec_filings_inserts_as_sec_filing_documents(mock_sec_filings_path: Path) -> None:
    repository = InMemoryDocumentRepository()

    result = await ingest_mock_sec_filings(repository, mock_sec_filings_path)
    stored_filings = await repository.list(source_type="sec_filing")

    assert len(result.inserted) == 2
    assert len(result.skipped_tickers) == 0
    assert len(stored_filings) == 2
    assert {document.company_ticker for document in stored_filings} == {"AAPL", "MSFT"}
    assert all(document.source_type == "sec_filing" for document in stored_filings)


@pytest.mark.asyncio
async def test_ingest_mock_sec_filings_can_filter_to_selected_tickers(mock_sec_filings_path: Path) -> None:
    repository = InMemoryDocumentRepository()

    result = await ingest_mock_sec_filings(repository, mock_sec_filings_path, tickers={"MSFT"})
    stored_msft_filings = await repository.list(source_type="sec_filing", company_ticker="MSFT")

    assert len(result.inserted) == 1
    assert len(result.skipped_tickers) == 1
    assert len(stored_msft_filings) == 1
    assert stored_msft_filings[0].company_ticker == "MSFT"
    assert stored_msft_filings[0].url is not None
