import uuid
from typing import Protocol

from app.qa.schemas import RetrievedChunk
from app.rag.chunking import DocumentChunk


class VectorStore(Protocol):
    async def upsert_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        ...


class SearchableVectorStore(VectorStore, Protocol):
    async def search_chunks(
        self,
        query_vector: list[float],
        limit: int,
        company_ticker: str | None = None,
    ) -> list[RetrievedChunk]:
        ...


class QdrantVectorStore:
    def __init__(self, qdrant_url: str, collection_name: str, vector_size: int) -> None:
        self._qdrant_url = qdrant_url
        self._collection_name = collection_name
        self._vector_size = vector_size

    async def upsert_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")
        if not chunks:
            return

        try:
            from qdrant_client import AsyncQdrantClient
            from qdrant_client.http import models
        except ModuleNotFoundError as exc:
            raise RuntimeError("The qdrant-client package is required for Qdrant upsert.") from exc

        client = AsyncQdrantClient(url=self._qdrant_url)
        try:
            await self._ensure_collection(client, models)
            points = [
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.document_id}:{chunk.chunk_index}")),
                    vector=vector,
                    payload={
                        "document_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "source_type": chunk.source_type,
                        "company_ticker": chunk.company_ticker,
                        "title": chunk.title,
                        "url": chunk.url,
                        "published_at": chunk.published_at,
                    },
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            await client.upsert(collection_name=self._collection_name, points=points)
        finally:
            await client.close()

    async def search_chunks(
        self,
        query_vector: list[float],
        limit: int,
        company_ticker: str | None = None,
    ) -> list[RetrievedChunk]:
        try:
            from qdrant_client import AsyncQdrantClient
            from qdrant_client.http import models
        except ModuleNotFoundError as exc:
            raise RuntimeError("The qdrant-client package is required for Qdrant search.") from exc

        query_filter = None
        if company_ticker:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="company_ticker",
                        match=models.MatchValue(value=company_ticker.strip().upper()),
                    )
                ]
            )

        client = AsyncQdrantClient(url=self._qdrant_url)
        try:
            points = await client.search(
                collection_name=self._collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
            return [self._point_to_retrieved_chunk(point) for point in points]
        finally:
            await client.close()

    async def _ensure_collection(self, client: object, models: object) -> None:
        collections = await client.get_collections()
        existing_names = {collection.name for collection in collections.collections}
        if self._collection_name in existing_names:
            return

        await client.create_collection(
            collection_name=self._collection_name,
            vectors_config=models.VectorParams(size=self._vector_size, distance=models.Distance.COSINE),
        )

    def _point_to_retrieved_chunk(self, point: object) -> RetrievedChunk:
        payload = point.payload or {}
        return RetrievedChunk(
            document_id=str(payload["document_id"]),
            chunk_index=int(payload["chunk_index"]),
            text=str(payload["text"]),
            source_type=str(payload["source_type"]),
            company_ticker=str(payload["company_ticker"]),
            title=str(payload["title"]),
            url=payload.get("url"),
            published_at=str(payload["published_at"]),
            score=float(point.score),
        )
