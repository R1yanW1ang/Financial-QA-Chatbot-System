from datetime import datetime, timezone

import pytest

from app.qa.schemas import AskRequest, RetrievedChunk
from app.qa.service import FinancialQAService
from app.rag.answering import GroundedAnswerGenerator
from app.rag.embeddings import HashEmbeddingModel
from app.rag.query_expansion import QueryExpander
from app.rag.reranking import CrossEncoderReranker
from app.rag.retrieval import VectorRetriever
from app.rag.self_query import RetrievalFilters, SelfQueryExtractor


class FakeVectorStore:
    def __init__(self, dense_lists: list[list[RetrievedChunk]], sparse_list: list[RetrievedChunk] | None = None) -> None:
        self.dense_lists = dense_lists
        self.sparse_list = sparse_list or []
        self.dense_calls = []
        self.sparse_calls = []

    async def upsert_chunks(self, chunks, vectors) -> None:
        return None

    async def search_dense(
        self,
        query_vector: list[float],
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        self.dense_calls.append({"limit": limit, "filters": filters, "dimension": len(query_vector)})
        index = min(len(self.dense_calls) - 1, len(self.dense_lists) - 1)
        return self._filtered(self.dense_lists[index], filters)[:limit]

    async def search_sparse(
        self,
        query_text: str,
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        self.sparse_calls.append({"limit": limit, "filters": filters, "query_text": query_text})
        return self._filtered(self.sparse_list, filters)[:limit]

    def _filtered(self, chunks: list[RetrievedChunk], filters: RetrievalFilters | None) -> list[RetrievedChunk]:
        if filters is None or filters.company_ticker is None:
            return chunks
        return [chunk for chunk in chunks if chunk.company_ticker == filters.company_ticker]


class FakeSelfQueryExtractor(SelfQueryExtractor):
    def __init__(self, filters: RetrievalFilters | None = None) -> None:
        self.filters = filters or RetrievalFilters()

    async def extract(self, question: str) -> RetrievalFilters:
        return self.filters


class FakeQueryExpander(QueryExpander):
    async def expand(self, question: str) -> list[str]:
        return [question, f"{question} revenue", f"{question} financial statement"]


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
        accession_number="0000320193-26-000013",
        filing_period="2026-Q1",
        section="Revenue",
        pages=[9],
        chunk_type="table",
    )


@pytest.mark.asyncio
async def test_query_expander_without_model_returns_normalized_question() -> None:
    expanded = await QueryExpander(model=None).expand("What drove   revenue growth?")

    assert expanded == ["What drove revenue growth?"]


@pytest.mark.asyncio
async def test_vector_retriever_fuses_dense_and_sparse_results_with_rrf() -> None:
    shared = chunk("doc-1", "sec_filing", "Apple total net sales were $111,184 million.", 0.8)
    sparse_only = chunk("doc-2", "sec_filing", "Total net sales by product category.", 0.7)
    vector_store = FakeVectorStore(
        dense_lists=[[shared], [shared], []],
        sparse_list=[sparse_only, shared],
    )
    retriever = VectorRetriever(vector_store, HashEmbeddingModel(dimension=8), candidate_limit=6, rrf_k=60)

    results = await retriever.retrieve(
        question="Apple total net sales March 28 2026",
        expanded_queries=["q1", "q2", "q3"],
        filters=RetrievalFilters(company_ticker="AAPL"),
    )

    assert len(vector_store.dense_calls) == 3
    assert len(vector_store.sparse_calls) == 1
    assert {(result.document_id, result.chunk_index) for result in results} == {("doc-1", 0), ("doc-2", 0)}
    assert results[0].document_id == "doc-1"


def test_cross_encoder_reranker_without_model_keeps_rrf_order() -> None:
    reranked = CrossEncoderReranker(model_name=None).rerank(
        "Apple revenue risk",
        [
            chunk("sec-1", "sec_filing", "Apple revenue and risk factors are discussed.", 0.3),
            chunk("news-1", "news", "Apple services revenue improved.", 0.1),
        ],
        limit=1,
    )

    assert reranked[0].document_id == "sec-1"


@pytest.mark.asyncio
async def test_grounded_answer_generator_prioritizes_sec_and_marks_news_low_confidence() -> None:
    answerer = GroundedAnswerGenerator()
    sec_response = await answerer.generate(
        "What drove Apple revenue?",
        [
            chunk("news-1", "news", "News said Apple services revenue improved.", 0.8),
            chunk("sec-1", "sec_filing", "Apple filing says services revenue growth offset hardware weakness.", 0.7),
        ],
        ["What drove Apple revenue?"],
    )
    news_response = await answerer.generate(
        "What drove Apple revenue?",
        [chunk("news-1", "news", "News said Apple services revenue improved.", 0.8)],
        ["What drove Apple revenue?"],
    )

    assert "SEC filings" in sec_response.answer
    assert "lower confidence" in news_response.answer


@pytest.mark.asyncio
async def test_financial_qa_service_uses_self_query_filters_and_optional_api_ticker() -> None:
    vector_store = FakeVectorStore(
        dense_lists=[[chunk("doc-1", "sec_filing", "Apple services revenue improved.", 0.8)]],
        sparse_list=[],
    )
    service = FinancialQAService(
        self_query_extractor=FakeSelfQueryExtractor(RetrievalFilters(company_ticker="MSFT")),
        query_expander=FakeQueryExpander(),
        retriever=VectorRetriever(vector_store, HashEmbeddingModel(dimension=8), candidate_limit=10),
        reranker=CrossEncoderReranker(model_name=None),
        answer_generator=GroundedAnswerGenerator(),
        rerank_top_k=5,
    )

    response = await service.ask(AskRequest(question="What drove Apple revenue?", company_ticker="AAPL"))

    assert response.answer
    assert vector_store.dense_calls[0]["filters"].company_ticker == "AAPL"


@pytest.mark.asyncio
async def test_financial_qa_service_refuses_without_evidence() -> None:
    service = FinancialQAService(
        self_query_extractor=FakeSelfQueryExtractor(),
        query_expander=FakeQueryExpander(),
        retriever=VectorRetriever(FakeVectorStore([[]]), HashEmbeddingModel(dimension=8), candidate_limit=10),
        reranker=CrossEncoderReranker(model_name=None),
        answer_generator=GroundedAnswerGenerator(),
    )

    response = await service.ask(AskRequest(question="What drove Apple revenue?"))

    assert "do not have enough retrieved evidence" in response.answer