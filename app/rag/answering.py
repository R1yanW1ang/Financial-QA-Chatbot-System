import re

from app.qa.schemas import AskResponse, RetrievedChunk


class GroundedAnswerGenerator:
    def __init__(self, model: str | None = None, max_context_chars: int = 14000) -> None:
        self._model = model
        self._max_context_chars = max_context_chars
        self._client = None
        if model:
            try:
                from openai import AsyncOpenAI
            except ModuleNotFoundError as exc:
                raise RuntimeError("The openai package is required for OpenAI answer generation.") from exc
            self._client = AsyncOpenAI()

    async def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        expanded_queries: list[str],
    ) -> AskResponse:
        if not chunks:
            return AskResponse(answer="I do not have enough retrieved evidence to answer this question.")

        ordered_chunks = self._prioritize_sec(chunks)
        source_types = sorted({chunk.source_type for chunk in ordered_chunks})
        confidence = self._confidence(source_types)

        if self._client is not None and self._model is not None:
            answer = await self._llm_answer(question, ordered_chunks)
        else:
            answer = self._fallback_answer(question, ordered_chunks, source_types)

        return AskResponse(answer=answer)

    def _prioritize_sec(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return sorted(chunks, key=lambda chunk: (chunk.source_type != "sec_filing", -chunk.score))

    def _confidence(self, source_types: list[str]) -> str:
        if "sec_filing" in source_types:
            return "high"
        if "news" in source_types:
            return "low_news_only"
        return "insufficient_evidence"

    async def _llm_answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        evidence = self._evidence_block(chunks)
        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial QA assistant. Answer only from the provided evidence. "
                        "If the evidence does not contain the answer, say you do not have enough evidence. "
                        "For numeric financial answers, preserve the reported unit and also provide a readable conversion when useful, "
                        "for example '$111,184 million ($111.184 billion)'. "
                        "Do not include citations, source IDs, or bracket references in the final answer. "
                        "Be concise and direct."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question:\n{question}\n\nEvidence:\n{evidence}",
                },
            ],
        )
        return (response.choices[0].message.content or "").strip()

    def _evidence_block(self, chunks: list[RetrievedChunk]) -> str:
        blocks: list[str] = []
        used_chars = 0
        for index, chunk in enumerate(chunks, start=1):
            metadata = [
                f"company={chunk.company_ticker}",
                f"source_type={chunk.source_type}",
                f"title={chunk.title}",
                f"filing_date={chunk.published_at}",
            ]
            if chunk.accession_number:
                metadata.append(f"accession_number={chunk.accession_number}")
            if chunk.filing_period:
                metadata.append(f"filing_period={chunk.filing_period}")
            if chunk.section:
                metadata.append(f"section={chunk.section}")
            if chunk.pages:
                metadata.append(f"pages={chunk.pages}")
            if chunk.chunk_type:
                metadata.append(f"chunk_type={chunk.chunk_type}")

            block = f"[{index}] " + "; ".join(metadata) + "\n" + chunk.text.strip()
            if used_chars + len(block) > self._max_context_chars:
                remaining = self._max_context_chars - used_chars
                if remaining <= 500:
                    break
                block = block[:remaining]
            blocks.append(block)
            used_chars += len(block)
        return "\n\n---\n\n".join(blocks)

    def _fallback_answer(self, question: str, chunks: list[RetrievedChunk], source_types: list[str]) -> str:
        evidence_sentences = [self._best_sentence(question, chunk.text) for chunk in chunks]
        prefix = (
            "Based on the retrieved SEC filings"
            if "sec_filing" in source_types
            else "Based only on retrieved news, which is lower confidence"
        )
        return f"{prefix}: " + " ".join(evidence_sentences)

    def _best_sentence(self, question: str, text: str) -> str:
        question_terms = {term for term in re.findall(r"[a-zA-Z0-9]+", question.casefold()) if len(term) > 2}
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
        if not sentences:
            return text[:280]

        def score(sentence: str) -> int:
            sentence_terms = set(re.findall(r"[a-zA-Z0-9]+", sentence.casefold()))
            return len(question_terms & sentence_terms)

        best = max(sentences, key=score)
        return best[:280]
