import json
from typing import Any


class QueryExpander:
    def __init__(self, model: str | None = None, variants: int = 3) -> None:
        self._model = model
        self._variants = variants
        self._client = None
        if model:
            try:
                from openai import AsyncOpenAI
            except ModuleNotFoundError as exc:
                raise RuntimeError("The openai package is required for LLM query expansion.") from exc
            self._client = AsyncOpenAI()

    async def expand(self, question: str) -> list[str]:
        normalized_question = " ".join(question.split())
        if self._client is None or self._model is None:
            return [normalized_question]

        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Generate exactly 3 semantically diverse search query rephrasings for a financial RAG system. "
                        "Keep the same company, metric, accounting concept, date, fiscal period, and form intent as the original question. "
                        "Use synonyms and alternate financial terminology, but do not broaden into related-but-different concepts. "
                        "Return JSON only: {\"queries\": [\"...\", \"...\", \"...\"]}."
                    ),
                },
                {"role": "user", "content": normalized_question},
            ],
        )
        content = response.choices[0].message.content or "{}"
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            data = {}
        return self._normalize_queries(data, normalized_question)

    def _normalize_queries(self, data: dict[str, Any], fallback: str) -> list[str]:
        raw_queries = data.get("queries") if isinstance(data, dict) else None
        queries = raw_queries if isinstance(raw_queries, list) else []
        cleaned = []
        for query in queries:
            normalized = " ".join(str(query).split())
            if normalized and normalized not in cleaned:
                cleaned.append(normalized)
            if len(cleaned) == self._variants:
                break
        if not cleaned:
            cleaned = [fallback]
        return cleaned[: self._variants]