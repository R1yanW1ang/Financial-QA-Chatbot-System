import argparse
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel, Field, HttpUrl

from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
from app.ingestion.company_registry import CompanyRegistry, load_company_registry
from app.models.document import DocumentCreate, DocumentRead, SourceType
from app.repositories.document_repository import DocumentRepository
from app.repositories.in_memory_document_repository import InMemoryDocumentRepository
from app.repositories.mongo_document_repository import MongoDocumentRepository

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPANY_WATCHLIST_PATH = PROJECT_ROOT / "data" / "company_watchlist.json"
DEFAULT_MOCK_NEWS_PATH = PROJECT_ROOT / "data" / "mock_news.json"


class MockNewsArticle(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    published_at: str
    url: HttpUrl | None = None


class NewsIngestionResult(BaseModel):
    inserted: list[DocumentRead]
    skipped_unlinked: list[MockNewsArticle]


def load_mock_news(path: Path) -> list[MockNewsArticle]:
    raw_articles = json.loads(path.read_text(encoding="utf-8"))
    return [MockNewsArticle.model_validate(article) for article in raw_articles]


def news_article_to_document(article: MockNewsArticle, company_registry: CompanyRegistry) -> DocumentCreate | None:
    linked_ticker = company_registry.link_text_to_ticker(f"{article.title}\n{article.content}")
    if linked_ticker is None:
        return None
    return DocumentCreate(
        source_type=SourceType.NEWS,
        company_ticker=linked_ticker,
        title=article.title,
        content=article.content,
        published_at=article.published_at,
        url=article.url,
    )


async def ingest_mock_news(
    repository: DocumentRepository,
    news_path: Path = DEFAULT_MOCK_NEWS_PATH,
    company_watchlist_path: Path = DEFAULT_COMPANY_WATCHLIST_PATH,
) -> NewsIngestionResult:
    company_registry = load_company_registry(company_watchlist_path)
    articles = load_mock_news(news_path)
    inserted: list[DocumentRead] = []
    skipped_unlinked: list[MockNewsArticle] = []
    for article in articles:
        document = news_article_to_document(article, company_registry)
        if document is None:
            skipped_unlinked.append(article)
            continue
        inserted.append(await repository.create(document))
    return NewsIngestionResult(inserted=inserted, skipped_unlinked=skipped_unlinked)


def build_repository() -> tuple[DocumentRepository, object | None, str]:
    settings = get_settings()
    try:
        mongo_client = create_mongo_client(settings)
        database = get_database(mongo_client, settings)
        return MongoDocumentRepository(database), mongo_client, "mongodb"
    except RuntimeError:
        return InMemoryDocumentRepository(), None, "memory"


async def async_main(news_path: Path, company_watchlist_path: Path) -> None:
    repository, mongo_client, backend = build_repository()
    try:
        result = await ingest_mock_news(repository, news_path, company_watchlist_path)
        print(f"storage_backend={backend}")
        print(f"inserted={len(result.inserted)}")
        print(f"skipped_unlinked={len(result.skipped_unlinked)}")
        for document in result.inserted:
            print(f"- {document.company_ticker}: {document.title}")
    finally:
        if mongo_client is not None:
            mongo_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local mock news JSON.")
    parser.add_argument("--news-path", type=Path, default=DEFAULT_MOCK_NEWS_PATH)
    parser.add_argument("--company-watchlist-path", type=Path, default=DEFAULT_COMPANY_WATCHLIST_PATH)
    args = parser.parse_args()
    asyncio.run(async_main(args.news_path, args.company_watchlist_path))


if __name__ == "__main__":
    main()