from app.qa.schemas import RetrievedChunk
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import SearchableVectorStore


class VectorRetriever:
    def __init__(
        self,
        vector_store: SearchableVectorStore,
        embedding_model: EmbeddingModel,
        candidate_limit: int = 30,
    ) -> None:
        self._vector_store = vector_store
        self._embedding_model = embedding_model
        self._candidate_limit = candidate_limit

    async def retrieve(
        self,
        expanded_queries: list[str],
        company_ticker: str | None = None,
    ) -> list[RetrievedChunk]:
        seen: set[tuple[str, int]] = set()
        results: list[RetrievedChunk] = []
        per_query_limit = max(1, self._candidate_limit // max(1, len(expanded_queries)))
        query_vectors = await self._embedding_model.embed_texts(expanded_queries)

        for query_vector in query_vectors:
            chunks = await self._vector_store.search_chunks(
                query_vector=query_vector,
                limit=per_query_limit,
                company_ticker=company_ticker,
            )
            for chunk in chunks:
                key = (chunk.document_id, chunk.chunk_index)
                if key in seen:
                    continue
                seen.add(key)
                results.append(chunk)

        return sorted(results, key=lambda chunk: chunk.score, reverse=True)[: self._candidate_limit]
