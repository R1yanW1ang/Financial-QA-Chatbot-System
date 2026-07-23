from datetime import datetime, timezone

import pytest

from app.qa.schemas import AskRequest, RetrievedChunk
from app.qa.service import FinancialQAService
from app.rag.answering import GroundedAnswerGenerator
from app.rag.embeddings import HashEmbeddingModel
from app.rag.query_expansion import QueryExpander
from app.rag.reranking import KeywordReranker
from app.rag.retrieval import VectorRetriever


class FakeVectorStore:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls = []

    async def search_chunks(
        self,
        query_vector: list[float],
        limit: int,
        company_ticker: str | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append({"limit": limit, "company_ticker": company_ticker, "dimension": len(query_vector)})
        filtered = [chunk for chunk in self.chunks if company_ticker is None or chunk.company_ticker == company_ticker]
        return filtered[:limit]


def chunk(
    document_id: str,
    source_type: str,
    text: str,
    score: float,
    ticker: str = "AAPL",
    index: int = 0,
) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=document_id,
        chunk_index=index,
        text=text,
        source_type=source_type,
        company_ticker=ticker,
        title=f"{ticker} source",
        url=f"https://example.com/{document_id}",
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
        score=score,
    )


def test_query_expander_adds_ticker_and_financial_terms() -> None:
    expanded = QueryExpander().expand("What drove revenue growth?", "aapl")

    assert expanded[0] == "What drove revenue growth?"
    assert "What drove revenue growth? AAPL" in expanded
    assert any("financial filing" in query for query in expanded)


@pytest.mark.asyncio
async def test_vector_retriever_expands_searches_and_deduplicates_chunks() -> None:
    duplicate = chunk("doc-1", "news", "Apple services revenue grew.", 0.8)
    vector_store = FakeVectorStore([duplicate, duplicate, chunk("doc-2", "sec_filing", "Apple filing risk factors.", 0.7)])
    retriever = VectorRetriever(vector_store, HashEmbeddingModel(dimension=8), candidate_limit=6)

    results = await retriever.retrieve(["Apple revenue", "AAPL revenue"], company_ticker="AAPL")

    assert len(vector_store.calls) == 2
    assert all(call["company_ticker"] == "AAPL" for call in vector_store.calls)
    assert len(results) == 2
    assert {(result.document_id, result.chunk_index) for result in results} == {("doc-1", 0), ("doc-2", 0)}


def test_reranker_prioritizes_relevance_and_sec_sources() -> None:
    reranked = KeywordReranker().rerank(
        "Apple revenue risk",
        [
            chunk("news-1", "news", "Apple revenue grew after product demand improved.", 0.7),
            chunk("sec-1", "sec_filing", "Apple revenue and risk factors are discussed in the filing.", 0.68),
        ],
        limit=1,
    )

    assert reranked[0].document_id == "sec-1"


def test_grounded_answer_generator_prioritizes_sec_and_marks_news_low_confidence() -> None:
    answerer = GroundedAnswerGenerator()
    sec_response = answerer.generate(
        "What drove Apple revenue?",
        [
            chunk("news-1", "news", "News said Apple services revenue improved.", 0.8),
            chunk("sec-1", "sec_filing", "Apple filing says services revenue growth offset hardware weakness.", 0.7),
        ],
        ["What drove Apple revenue?"],
    )
    news_response = answerer.generate(
        "What drove Apple revenue?",
        [chunk("news-1", "news", "News said Apple services revenue improved.", 0.8)],
        ["What drove Apple revenue?"],
    )

    assert sec_response.confidence == "high"
    assert sec_response.citations[0].source_type == "sec_filing"
    assert news_response.confidence == "low_news_only"
    assert "lower confidence" in news_response.answer


@pytest.mark.asyncio
async def test_financial_qa_service_returns_top_chunks_and_citations() -> None:
    service = FinancialQAService(
        query_expander=QueryExpander(),
        retriever=VectorRetriever(
            FakeVectorStore([
                chunk("doc-1", "news", "Apple services revenue improved.", 0.8),
                chunk("doc-2", "sec_filing", "Apple filing discusses services revenue growth.", 0.75),
            ]),
            HashEmbeddingModel(dimension=8),
            candidate_limit=10,
        ),
        reranker=KeywordReranker(),
        answer_generator=GroundedAnswerGenerator(),
        rerank_top_k=5,
    )

    response = await service.ask(AskRequest(question="What drove Apple revenue?", company_ticker="AAPL"))

    assert response.answer
    assert response.citations
    assert response.retrieved_chunks
    assert response.source_types == ["news", "sec_filing"]
    assert response.confidence == "high"


@pytest.mark.asyncio
async def test_financial_qa_service_refuses_without_evidence() -> None:
    service = FinancialQAService(
        query_expander=QueryExpander(),
        retriever=VectorRetriever(FakeVectorStore([]), HashEmbeddingModel(dimension=8), candidate_limit=10),
        reranker=KeywordReranker(),
        answer_generator=GroundedAnswerGenerator(),
    )

    response = await service.ask(AskRequest(question="What drove Apple revenue?"))

    assert response.confidence == "insufficient_evidence"
    assert response.citations == []
    assert "do not have enough retrieved evidence" in response.answer
