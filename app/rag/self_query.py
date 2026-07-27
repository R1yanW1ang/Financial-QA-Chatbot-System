import json
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class RetrievalFilters:
    company_ticker: str | None = None
    filing_period: str | None = None
    report_date: str | None = None
    form_type: str | None = None

    def with_company_ticker(self, company_ticker: str | None) -> "RetrievalFilters":
        ticker = company_ticker.strip().upper() if company_ticker else None
        return replace(self, company_ticker=ticker)


class SelfQueryExtractor:
    def __init__(self, model: str | None = None) -> None:
        self._model = model
        self._client = None
        if model:
            try:
                from openai import AsyncOpenAI
            except ModuleNotFoundError as exc:
                raise RuntimeError("The openai package is required for LLM self-query extraction.") from exc
            self._client = AsyncOpenAI()

    async def extract(self, question: str) -> RetrievalFilters:
        if self._client is None or self._model is None:
            return RetrievalFilters()

        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract only explicit retrieval filters from the financial question. "
                        "Return JSON with keys company_ticker, filing_period, report_date, form_type. "
                        "Use null when absent or uncertain. Convert company names to public tickers when obvious, "
                        "for example Apple or Apple Inc. -> AAPL. Normalize form_type like 10-Q or 10-K. "
                        "Normalize report_date as YYYY-MM-DD when the question names a period-ended date. "
                        "Normalize filing_period like 2026-Q1 only when explicitly implied by the question. "
                        "Do not infer unrelated filters."
                    ),
                },
                {"role": "user", "content": question},
            ],
        )
        content = response.choices[0].message.content or "{}"
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            data = {}
        return self._from_payload(data)

    def _from_payload(self, data: dict[str, Any]) -> RetrievalFilters:
        return RetrievalFilters(
            company_ticker=self._clean_ticker(data.get("company_ticker")),
            filing_period=self._clean_string(data.get("filing_period")),
            report_date=self._clean_string(data.get("report_date")),
            form_type=self._clean_string(data.get("form_type")),
        )

    def _clean_ticker(self, value: Any) -> str | None:
        cleaned = self._clean_string(value)
        return cleaned.upper() if cleaned else None

    def _clean_string(self, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned or cleaned.casefold() in {"null", "none", "unknown", "n/a"}:
            return None
        return cleaned