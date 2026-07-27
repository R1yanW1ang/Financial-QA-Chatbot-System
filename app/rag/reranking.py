from app.qa.schemas import RetrievedChunk


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = "BAAI/bge-reranker-base") -> None:
        self._model_name = model_name
        self._model = None
        if model_name:
            try:
                from sentence_transformers import CrossEncoder
            except ModuleNotFoundError as exc:
                raise RuntimeError("The sentence-transformers package is required for cross-encoder reranking.") from exc
            self._model = CrossEncoder(model_name)

    def rerank(self, question: str, chunks: list[RetrievedChunk], limit: int = 5) -> list[RetrievedChunk]:
        if not chunks:
            return []
        if self._model is None:
            return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)[:limit]

        pairs = [(question, self._chunk_text(chunk)) for chunk in chunks]
        scores = self._model.predict(pairs)
        scored_chunks = [chunk.model_copy(update={"score": float(score)}) for chunk, score in zip(chunks, scores, strict=True)]
        return sorted(scored_chunks, key=lambda chunk: chunk.score, reverse=True)[:limit]

    def _chunk_text(self, chunk: RetrievedChunk) -> str:
        metadata = f"{chunk.title}\n{chunk.section or ''}\n{chunk.filing_period or ''}\n{chunk.published_at}"
        return f"{metadata}\n{chunk.text}"