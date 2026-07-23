import re


class QueryExpander:
    def expand(self, question: str, company_ticker: str | None = None) -> list[str]:
        normalized_question = " ".join(question.split())
        queries = [normalized_question]

        ticker = company_ticker.strip().upper() if company_ticker else self._extract_ticker(normalized_question)
        if ticker:
            queries.append(f"{normalized_question} {ticker}")
            queries.append(f"{normalized_question} financial filing annual quarterly revenue risk")

        return list(dict.fromkeys(query for query in queries if query))

    def _extract_ticker(self, question: str) -> str | None:
        matches = re.findall(r"\\b[A-Z]{1,5}\\b", question)
        common_words = {"WHAT", "WHY", "HOW", "DID", "THE", "AND", "SEC", "RAG", "QA"}
        for match in matches:
            if match not in common_words:
                return match
        return None
