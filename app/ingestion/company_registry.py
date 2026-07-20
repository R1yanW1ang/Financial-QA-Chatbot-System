import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    aliases: tuple[str, ...]

    @property
    def match_terms(self) -> tuple[str, ...]:
        return (self.ticker, self.name, *self.aliases)


class CompanyRegistry:
    def __init__(self, companies: list[Company]) -> None:
        self._companies = companies

    def link_text_to_ticker(self, text: str) -> str | None:
        normalized_text = text.casefold()
        for company in self._companies:
            for term in company.match_terms:
                if term.casefold() in normalized_text:
                    return company.ticker
        return None


def load_company_registry(path: Path) -> CompanyRegistry:
    raw_companies = json.loads(path.read_text(encoding="utf-8"))
    companies = [
        Company(
            ticker=item["ticker"].strip().upper(),
            name=item["name"].strip(),
            aliases=tuple(alias.strip() for alias in item.get("aliases", [])),
        )
        for item in raw_companies
    ]
    return CompanyRegistry(companies)