from dataclasses import dataclass
from datetime import date

import httpx

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_no_dashes}/{primary_document}"


@dataclass(frozen=True)
class EdgarFiling:
    accession_number: str
    company_ticker: str
    company_name: str
    cik: str
    form_type: str
    filing_date: date
    report_date: date | None
    primary_document: str
    edgar_url: str

    @property
    def filing_year(self) -> int:
        return self.filing_date.year


def infer_quarter(report_date: date | None, filing_date: date) -> str:
    basis = report_date or filing_date
    quarter = ((basis.month - 1) // 3) + 1
    return f"{basis.year}-Q{quarter}"


class EdgarClient:
    def __init__(self, user_agent: str) -> None:
        self._headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}

    async def list_recent_filings(
        self,
        *,
        cik: str,
        company_ticker: str,
        company_name: str,
        form_type: str,
        target_year: int,
    ) -> list[EdgarFiling]:
        normalized_cik = cik.zfill(10)
        url = SEC_SUBMISSIONS_URL.format(cik=normalized_cik)
        async with httpx.AsyncClient(headers=self._headers, timeout=30.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            payload = response.json()

        recent = payload.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accession_numbers = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        primary_documents = recent.get("primaryDocument", [])

        filings: list[EdgarFiling] = []
        for index, form in enumerate(forms):
            if form != form_type:
                continue
            filing_date = date.fromisoformat(filing_dates[index])
            if filing_date.year != target_year:
                continue
            report_date = date.fromisoformat(report_dates[index]) if report_dates[index] else None
            accession_number = accession_numbers[index]
            primary_document = primary_documents[index]
            accession_no_dashes = accession_number.replace("-", "")
            edgar_url = SEC_ARCHIVES_URL.format(
                cik_int=str(int(normalized_cik)),
                accession_no_dashes=accession_no_dashes,
                primary_document=primary_document,
            )
            filings.append(
                EdgarFiling(
                    accession_number=accession_number,
                    company_ticker=company_ticker.upper(),
                    company_name=company_name,
                    cik=normalized_cik,
                    form_type=form,
                    filing_date=filing_date,
                    report_date=report_date,
                    primary_document=primary_document,
                    edgar_url=edgar_url,
                )
            )
        return filings

    async def download_filing(self, filing: EdgarFiling) -> bytes:
        async with httpx.AsyncClient(headers=self._headers, timeout=60.0, follow_redirects=True) as client:
            response = await client.get(filing.edgar_url)
            response.raise_for_status()
            return response.content
