import uuid
from typing import Protocol

from app.qa.schemas import RetrievedChunk
from app.rag.chunking import DocumentChunk
from app.rag.self_query import RetrievalFilters
from app.rag.sparse import SparseTextEncoder


class VectorStore(Protocol):
    async def upsert_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        ...

    async def search_dense(
        self,
        query_vector: list[float],
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        ...

    async def search_sparse(
        self,
        query_text: str,
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        ...


class QdrantVectorStore:
    def __init__(
        self,
        qdrant_url: str,
        collection_name: str,
        vector_size: int,
        api_key: str | None = None,
        vector_name: str | None = None,
        sparse_vector_name: str | None = "BM25",
        sparse_encoder: SparseTextEncoder | None = None,
    ) -> None:
        self._qdrant_url = qdrant_url
        self._collection_name = collection_name
        self._vector_size = vector_size
        self._api_key = api_key
        self._vector_name = vector_name
        self._sparse_vector_name = sparse_vector_name
        self._sparse_encoder = sparse_encoder or SparseTextEncoder()
        self._payload_indexes_ensured = False
        self._sparse_vectors_ensured = False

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

        client = AsyncQdrantClient(url=self._qdrant_url, api_key=self._api_key)
        try:
            await self._ensure_collection(client, models)
            points = [
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.document_id}:{chunk.chunk_index}")),
                    vector=self._point_vectors(models, vector, chunk.text),
                    payload={
                        "document_id": chunk.document_id,
                        "doc_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "chunk_id": chunk.chunk_index,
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

    async def search_dense(
        self,
        query_vector: list[float],
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        try:
            from qdrant_client import AsyncQdrantClient
            from qdrant_client.http import models
        except ModuleNotFoundError as exc:
            raise RuntimeError("The qdrant-client package is required for Qdrant search.") from exc

        client = AsyncQdrantClient(url=self._qdrant_url, api_key=self._api_key)
        try:
            await self._ensure_payload_indexes(client, models)
            query = (self._vector_name, query_vector) if self._vector_name else query_vector
            points = await client.search(
                collection_name=self._collection_name,
                query_vector=query,
                query_filter=self._qdrant_filter(models, filters),
                limit=limit,
                with_payload=True,
            )
            return [self._point_to_retrieved_chunk(point) for point in points]
        finally:
            await client.close()

    async def search_sparse(
        self,
        query_text: str,
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        if not self._sparse_vector_name:
            return []

        try:
            from qdrant_client import AsyncQdrantClient
            from qdrant_client.http import models
        except ModuleNotFoundError as exc:
            raise RuntimeError("The qdrant-client package is required for Qdrant sparse search.") from exc

        indices, values = self._sparse_encoder.encode(query_text)
        if not indices:
            return []

        client = AsyncQdrantClient(url=self._qdrant_url, api_key=self._api_key)
        try:
            await self._ensure_sparse_vectors(client, models)
            await self._ensure_payload_indexes(client, models)
            points = await client.search(
                collection_name=self._collection_name,
                query_vector=models.NamedSparseVector(
                    name=self._sparse_vector_name,
                    vector=models.SparseVector(indices=indices, values=values),
                ),
                query_filter=self._qdrant_filter(models, filters),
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
            await self._ensure_sparse_vectors(client, models)
            await self._ensure_payload_indexes(client, models)
            return

        vectors_config = (
            {self._vector_name: models.VectorParams(size=self._vector_size, distance=models.Distance.COSINE)}
            if self._vector_name
            else models.VectorParams(size=self._vector_size, distance=models.Distance.COSINE)
        )
        sparse_vectors_config = self._sparse_vectors_config(models)
        await client.create_collection(
            collection_name=self._collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )
        await self._ensure_payload_indexes(client, models)

    def _sparse_vectors_config(self, models: object) -> dict[str, object] | None:
        if not self._sparse_vector_name:
            return None
        return {
            self._sparse_vector_name: models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=True),
                modifier=models.Modifier.IDF,
            )
        }

    async def _ensure_sparse_vectors(self, client: object, models: object) -> None:
        if self._sparse_vectors_ensured:
            return
        sparse_vectors_config = self._sparse_vectors_config(models)
        if sparse_vectors_config is None:
            self._sparse_vectors_ensured = True
            return
        try:
            await client.update_collection(
                collection_name=self._collection_name,
                sparse_vectors_config=sparse_vectors_config,
            )
        except Exception as exc:
            message = str(exc).casefold()
            if "already" in message or "exists" in message:
                self._sparse_vectors_ensured = True
                return
            raise
        self._sparse_vectors_ensured = True

    def _point_vectors(self, models: object, dense_vector: list[float], text: str) -> object:
        if not self._vector_name and not self._sparse_vector_name:
            return dense_vector

        vectors: dict[str, object] = {}
        if self._vector_name:
            vectors[self._vector_name] = dense_vector
        if self._sparse_vector_name:
            indices, values = self._sparse_encoder.encode(text)
            vectors[self._sparse_vector_name] = models.SparseVector(indices=indices, values=values)
        return vectors

    def _qdrant_filter(self, models: object, filters: RetrievalFilters | None) -> object | None:
        if filters is None:
            return None

        conditions = []
        if filters.company_ticker:
            conditions.append(self._match(models, "company_ticker", filters.company_ticker.upper()))
        if filters.filing_period:
            conditions.append(self._match(models, "filing_period", filters.filing_period))
        if filters.report_date:
            conditions.append(self._match(models, "report_date", filters.report_date))
        if filters.form_type:
            conditions.append(self._match(models, "form_type", filters.form_type.upper()))

        return models.Filter(must=conditions) if conditions else None

    def _match(self, models: object, key: str, value: str) -> object:
        return models.FieldCondition(key=key, match=models.MatchValue(value=value))

    async def _ensure_payload_indexes(self, client: object, models: object) -> None:
        if self._payload_indexes_ensured:
            return

        indexes = {
            "company_ticker": models.PayloadSchemaType.KEYWORD,
            "form_type": models.PayloadSchemaType.KEYWORD,
            "filing_period": models.PayloadSchemaType.KEYWORD,
            "report_date": models.PayloadSchemaType.KEYWORD,
            "accession_number": models.PayloadSchemaType.KEYWORD,
            "chunk_type": models.PayloadSchemaType.KEYWORD,
            "section": models.PayloadSchemaType.KEYWORD,
            "section_type": models.PayloadSchemaType.KEYWORD,
            "chunk_id": models.PayloadSchemaType.INTEGER,
            "pages": models.PayloadSchemaType.INTEGER,
        }
        for field_name, schema in indexes.items():
            await self._create_payload_index(client, field_name, schema)
        self._payload_indexes_ensured = True

    async def _create_payload_index(self, client: object, field_name: str, field_schema: object) -> None:
        try:
            await client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )
        except Exception as exc:
            message = str(exc).casefold()
            if "already" in message and "index" in message:
                return
            raise

    def _point_to_retrieved_chunk(self, point: object) -> RetrievedChunk:
        payload = point.payload or {}
        document_id = str(payload.get("doc_id") or payload.get("document_id") or point.id)
        chunk_index = int(payload.get("chunk_id", payload.get("chunk_index", 0)) or 0)
        source_type = str(payload.get("source_type") or "sec_filing")
        title = str(
            payload.get("title")
            or payload.get("section")
            or payload.get("table_title")
            or payload.get("accession_number")
            or "SEC filing chunk"
        )
        published_at = str(payload.get("published_at") or payload.get("filing_date") or "")

        return RetrievedChunk(
            document_id=document_id,
            chunk_index=chunk_index,
            text=str(payload.get("text", "")),
            source_type=source_type,
            company_ticker=str(payload.get("company_ticker", "")),
            title=title,
            url=payload.get("url") or payload.get("edgar_url"),
            published_at=published_at,
            score=float(point.score),
            accession_number=payload.get("accession_number"),
            filing_period=payload.get("filing_period"),
            section=payload.get("section"),
            pages=payload.get("pages"),
            chunk_type=payload.get("chunk_type"),
        )