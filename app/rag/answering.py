import re

from app.qa.schemas import AskResponse, Citation, RetrievedChunk


class GroundedAnswerGenerator:
    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        expanded_queries: list[str],
    ) -> AskResponse:
        if not chunks:
            return AskResponse(
                answer="I do not have enough retrieved evidence to answer this question.",
                citations=[],
                source_types=[],
                confidence="insufficient_evidence",
                expanded_queries=expanded_queries,
                retrieved_chunks=[],
            )

        ordered_chunks = self._prioritize_sec(chunks)
        citations = [self._citation(index + 1, chunk) for index, chunk in enumerate(ordered_chunks)]
        source_types = sorted({chunk.source_type for chunk in ordered_chunks})
        confidence = self._confidence(source_types)
        evidence_sentences = [self._best_sentence(question, chunk.text) for chunk in ordered_chunks]
        evidence_lines = [f"[{index + 1}] {sentence}" for index, sentence in enumerate(evidence_sentences)]
        prefix = "Based on the retrieved SEC filings" if "sec_filing" in source_types else "Based only on retrieved news, which is lower confidence"
        answer = f"{prefix}: " + " ".join(evidence_lines)

        return AskResponse(
            answer=answer,
            citations=citations,
            source_types=source_types,
            confidence=confidence,
            expanded_queries=expanded_queries,
            retrieved_chunks=ordered_chunks,
        )

    def _prioritize_sec(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return sorted(chunks, key=lambda chunk: (chunk.source_type != "sec_filing", -chunk.score))

    def _citation(self, citation_id: int, chunk: RetrievedChunk) -> Citation:
        return Citation(
            citation_id=citation_id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            source_type=chunk.source_type,
            company_ticker=chunk.company_ticker,
            title=chunk.title,
            url=chunk.url,
            published_at=chunk.published_at,
        )

    def _confidence(self, source_types: list[str]) -> str:
        if "sec_filing" in source_types:
            return "high"
        if "news" in source_types:
            return "low_news_only"
        return "insufficient_evidence"

    def _best_sentence(self, question: str, text: str) -> str:
        question_terms = {term for term in re.findall(r"[a-zA-Z0-9]+", question.casefold()) if len(term) > 2}
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\\s+", text) if sentence.strip()]
        if not sentences:
            return text[:280]

        def score(sentence: str) -> int:
            sentence_terms = set(re.findall(r"[a-zA-Z0-9]+", sentence.casefold()))
            return len(question_terms & sentence_terms)

        best = max(sentences, key=score)
        return best[:280]
