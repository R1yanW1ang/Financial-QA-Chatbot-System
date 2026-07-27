from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router
from app.qa.schemas import AskRequest, AskResponse
from app.repositories.in_memory_document_repository import InMemoryDocumentRepository


class FakeQAService:
    async def ask(self, request: AskRequest) -> AskResponse:
        return AskResponse(answer=f"Answer for: {request.question}")


@asynccontextmanager
async def app_lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.document_repository = InMemoryDocumentRepository()
    app.state.qa_service = FakeQAService()
    yield


def create_test_app() -> FastAPI:
    app = FastAPI(lifespan=app_lifespan)
    app.include_router(router)
    return app


def test_health_returns_ok() -> None:
    with TestClient(create_test_app()) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "financial-qa-api"}


def test_create_and_filter_mock_documents() -> None:
    with TestClient(create_test_app()) as client:
        news_response = client.post(
            "/documents/mock",
            json={
                "source_type": "news",
                "company_ticker": "aapl",
                "title": "Apple services revenue grows",
                "content": "Apple reported stronger services revenue.",
                "published_at": "2026-07-19T12:00:00Z",
                "url": "https://example.com/apple-news",
            },
        )
        filing_response = client.post(
            "/documents/mock",
            json={
                "source_type": "sec_filing",
                "company_ticker": "MSFT",
                "title": "Microsoft 10-Q",
                "content": "Microsoft reported cloud revenue growth.",
                "published_at": "2026-07-18T12:00:00Z",
                "url": "https://example.com/msft-10q",
            },
        )
        filtered_response = client.get("/documents?source_type=news&company_ticker=AAPL")

    assert news_response.status_code == 201
    assert filing_response.status_code == 201

    documents = filtered_response.json()
    assert len(documents) == 1
    assert documents[0]["source_type"] == "news"
    assert documents[0]["company_ticker"] == "AAPL"


def test_ask_endpoint_returns_grounded_answer_shape() -> None:
    with TestClient(create_test_app()) as client:
        response = client.post("/ask", json={"question": "What drove Apple revenue?", "company_ticker": "AAPL"})

    assert response.status_code == 200
    assert response.text == "Answer for: What drove Apple revenue?"
