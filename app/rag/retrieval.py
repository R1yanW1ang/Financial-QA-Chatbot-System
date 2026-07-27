from app.qa.schemas import RetrievedChunk
from app.rag.embeddings import EmbeddingModel
from app.rag.self_query import RetrievalFilters
from app.rag.vector_store import VectorStore


class VectorRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        candidate_limit: int = 30,
        rrf_k: int = 60,
    ) -> None:
        self._vector_store = vector_store
        self._embedding_model = embedding_model
        self._candidate_limit = candidate_limit
        self._rrf_k = rrf_k

    async def retrieve(
        self,
        question: str,
        expanded_queries: list[str],
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        queries = expanded_queries[:3] or [question]
        query_vectors = await self._embedding_model.embed_texts(queries)

        result_lists: list[list[RetrievedChunk]] = []
        for query_vector in query_vectors:
            result_lists.append(
                await self._vector_store.search_dense(
                    query_vector=query_vector,
                    limit=self._candidate_limit,
                    filters=filters,
                )
            )

        result_lists.append(
            await self._vector_store.search_sparse(
                query_text=question,
                limit=self._candidate_limit,
                filters=filters,
            )
        )

        return self._rrf(result_lists)[: self._candidate_limit]

    def _rrf(self, result_lists: list[list[RetrievedChunk]]) -> list[RetrievedChunk]:
        scores: dict[tuple[str, int], float] = {}
        chunks: dict[tuple[str, int], RetrievedChunk] = {}

        for result_list in result_lists:
            for rank, chunk in enumerate(result_list, start=1):
                key = (chunk.document_id, chunk.chunk_index)
                scores[key] = scores.get(key, 0.0) + (1.0 / (self._rrf_k + rank))
                if key not in chunks or chunk.score > chunks[key].score:
                    chunks[key] = chunk

        fused = [chunk.model_copy(update={"score": scores[key]}) for key, chunk in chunks.items()]
        return sorted(fused, key=lambda chunk: chunk.score, reverse=True)