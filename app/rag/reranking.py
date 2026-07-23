import re

from app.qa.schemas import RetrievedChunk


class KeywordReranker:
    def rerank(self, question: str, chunks: list[RetrievedChunk], limit: int = 5) -> list[RetrievedChunk]:
        question_terms = self._terms(question)
        scored_chunks = []
        for chunk in chunks:
            chunk_terms = self._terms(f"{chunk.title} {chunk.text}")
            overlap = len(question_terms & chunk_terms)
            sec_boost = 0.05 if chunk.source_type == "sec_filing" else 0.0
            rerank_score = chunk.score + (overlap * 0.03) + sec_boost
            scored_chunks.append(chunk.model_copy(update={"score": rerank_score}))

        return sorted(scored_chunks, key=lambda chunk: chunk.score, reverse=True)[:limit]

    def _terms(self, text: str) -> set[str]:
        return {term for term in re.findall(r"[a-zA-Z0-9]+", text.casefold()) if len(term) > 2}
