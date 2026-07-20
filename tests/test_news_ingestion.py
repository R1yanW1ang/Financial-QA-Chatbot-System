import json
from pathlib import Path

import pytest

from app.ingestion.company_registry import load_company_registry
from app.ingestion.news_mock import ingest_mock_news, load_mock_news, news_article_to_document
from app.repositories.in_memory_document_repository import InMemoryDocumentRepository


@pytest.fixture
def company_watchlist_path(tmp_path: Path) -> Path:
    path = tmp_path / "company_watchlist.json"
    path.write_text(json.dumps([
        {"ticker": "AAPL", "name": "Apple Inc.", "aliases": ["Apple", "iPhone maker"]},
        {"ticker": "MSFT", "name": "Microsoft Corporation", "aliases": ["Microsoft", "Azure"]},
    ]), encoding="utf-8")
    return path


@pytest.fixture
def mock_news_path(tmp_path: Path) -> Path:
    path = tmp_path / "mock_news.json"
    path.write_text(json.dumps([
        {"title": "Apple services revenue grows", "content": "Apple reported stronger services revenue.", "published_at": "2026-07-19T12:00:00Z", "url": "https://example.com/apple-news"},
        {"title": "Azure demand remains resilient", "content": "Microsoft said cloud demand remained strong.", "published_at": "2026-07-19T13:00:00Z", "url": "https://example.com/msft-news"},
        {"title": "Market futures edge higher", "content": "Investors waited for earnings reports.", "published_at": "2026-07-19T14:00:00Z", "url": "https://example.com/market-news"}
    ]), encoding="utf-8")
    return path


def test_company_registry_links_ticker_name_and_alias(company_watchlist_path: Path) -> None:
    registry = load_company_registry(company_watchlist_path)
    assert registry.link_text_to_ticker("AAPL shares moved higher") == "AAPL"
    assert registry.link_text_to_ticker("Apple Inc. reported earnings") == "AAPL"
    assert registry.link_text_to_ticker("Azure demand remains strong") == "MSFT"
    assert registry.link_text_to_ticker("Unlinked market story") is None


def test_news_article_to_document_sets_news_source_and_linked_ticker(company_watchlist_path: Path, mock_news_path: Path) -> None:
    registry = load_company_registry(company_watchlist_path)
    article = load_mock_news(mock_news_path)[0]
    document = news_article_to_document(article, registry)
    assert document is not None
    assert document.source_type == "news"
    assert document.company_ticker == "AAPL"
    assert document.title == "Apple services revenue grows"


@pytest.mark.asyncio
async def test_ingest_mock_news_inserts_linked_articles_and_skips_unlinked(company_watchlist_path: Path, mock_news_path: Path) -> None:
    repository = InMemoryDocumentRepository()
    result = await ingest_mock_news(repository, mock_news_path, company_watchlist_path)
    stored_news = await repository.list(source_type="news")
    assert len(result.inserted) == 2
    assert len(result.skipped_unlinked) == 1
    assert len(stored_news) == 2
    assert {document.company_ticker for document in stored_news} == {"AAPL", "MSFT"}