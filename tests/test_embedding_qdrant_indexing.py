from datetime import datetime, timezone

import pytest

from app.messaging.events import DocumentChangeEvent
from app.models.document import DocumentRead, SourceType
from app.rag.chunking import DocumentChunk, TextChunker
from app.rag.embeddings import HashEmbeddingModel
from app.rag.indexing import DocumentEmbeddingProcessor


class FakeRepository:
    def __init__(self, document: DocumentRead | None) -> None:
        self.document = document
        self.requested_id = None

    async def get(self, document_id: str) -> DocumentRead | None:
        self.requested_id = document_id
        return self.document


class FakeVectorStore:
    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.vectors: list[list[float]] = []

    async def upsert_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        self.chunks = chunks
        self.vectors = vectors


def make_document(content: str) -> DocumentRead:
    return DocumentRead(
        id="doc-1",
        source_type=SourceType.SEC_FILING,
        company_ticker="AAPL",
        title="AAPL 10-K",
        content=content,
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        ingested_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        url="https://example.com/aapl-10k",
    )


def make_event(operation_type: str = "insert") -> DocumentChangeEvent:
    return DocumentChangeEvent(
        operation_type=operation_type,
        document_id="doc-1",
        source_type="sec_filing",
        company_ticker="AAPL",
        title="AAPL 10-K",
        occurred_at=datetime(2026, 7, 20, tzinfo=timezone.utc),
    )


def test_text_chunker_splits_document_and_preserves_metadata() -> None:
    document = make_document("abcdefghij" * 6)
    chunks = TextChunker(chunk_size=25, chunk_overlap=5).split(document)

    assert len(chunks) == 3
    assert chunks[0].document_id == "doc-1"
    assert chunks[0].chunk_index == 0
    assert chunks[0].source_type == "sec_filing"
    assert chunks[0].company_ticker == "AAPL"
    assert chunks[0].url == "https://example.com/aapl-10k"


@pytest.mark.asyncio
async def test_hash_embedding_model_returns_stable_normalized_vectors() -> None:
    model = HashEmbeddingModel(dimension=16)

    first = await model.embed_texts(["Apple revenue growth"])
    second = await model.embed_texts(["Apple revenue growth"])

    assert first == second
    assert len(first[0]) == 16
    assert sum(value * value for value in first[0]) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_document_embedding_processor_fetches_chunks_embeds_and_upserts() -> None:
    repository = FakeRepository(make_document("Apple revenue growth " * 80))
    vector_store = FakeVectorStore()
    processor = DocumentEmbeddingProcessor(
        repository=repository,
        chunker=TextChunker(chunk_size=100, chunk_overlap=20),
        embedding_model=HashEmbeddingModel(dimension=32),
        vector_store=vector_store,
    )

    result = await processor.process_event(make_event())

    assert repository.requested_id == "doc-1"
    assert result.skipped is False
    assert result.chunks_upserted == len(vector_store.chunks)
    assert len(vector_store.chunks) > 1
    assert len(vector_store.vectors) == len(vector_store.chunks)
    assert len(vector_store.vectors[0]) == 32
    assert vector_store.chunks[0].company_ticker == "AAPL"


@pytest.mark.asyncio
async def test_document_embedding_processor_skips_missing_document() -> None:
    processor = DocumentEmbeddingProcessor(
        repository=FakeRepository(None),
        chunker=TextChunker(),
        embedding_model=HashEmbeddingModel(),
        vector_store=FakeVectorStore(),
    )

    result = await processor.process_event(make_event())

    assert result.skipped is True
    assert result.reason == "document not found"
