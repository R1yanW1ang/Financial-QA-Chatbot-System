from app.qa.schemas import AskRequest, AskResponse
from app.rag.answering import GroundedAnswerGenerator
from app.rag.query_expansion import QueryExpander
from app.rag.reranking import KeywordReranker
from app.rag.retrieval import VectorRetriever


class FinancialQAService:
    def __init__(
        self,
        query_expander: QueryExpander,
        retriever: VectorRetriever,
        reranker: KeywordReranker,
        answer_generator: GroundedAnswerGenerator,
        rerank_top_k: int = 5,
    ) -> None:
        self._query_expander = query_expander
        self._retriever = retriever
        self._reranker = reranker
        self._answer_generator = answer_generator
        self._rerank_top_k = rerank_top_k

    async def ask(self, request: AskRequest) -> AskResponse:
        ticker = request.company_ticker.strip().upper() if request.company_ticker else None
        expanded_queries = self._query_expander.expand(request.question, ticker)
        candidates = await self._retriever.retrieve(expanded_queries, company_ticker=ticker)
        top_chunks = self._reranker.rerank(request.question, candidates, limit=self._rerank_top_k)
        return self._answer_generator.generate(request.question, top_chunks, expanded_queries)
