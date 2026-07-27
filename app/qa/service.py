from app.qa.schemas import AskRequest, AskResponse
from app.rag.answering import GroundedAnswerGenerator
from app.rag.query_expansion import QueryExpander
from app.rag.reranking import CrossEncoderReranker
from app.rag.retrieval import VectorRetriever
from app.rag.self_query import SelfQueryExtractor


class FinancialQAService:
    def __init__(
        self,
        self_query_extractor: SelfQueryExtractor,
        query_expander: QueryExpander,
        retriever: VectorRetriever,
        reranker: CrossEncoderReranker,
        answer_generator: GroundedAnswerGenerator,
        rerank_top_k: int = 5,
    ) -> None:
        self._self_query_extractor = self_query_extractor
        self._query_expander = query_expander
        self._retriever = retriever
        self._reranker = reranker
        self._answer_generator = answer_generator
        self._rerank_top_k = rerank_top_k

    async def ask(self, request: AskRequest) -> AskResponse:
        filters = await self._self_query_extractor.extract(request.question)
        if request.company_ticker:
            filters = filters.with_company_ticker(request.company_ticker)

        expanded_queries = await self._query_expander.expand(request.question)
        candidates = await self._retriever.retrieve(
            question=request.question,
            expanded_queries=expanded_queries,
            filters=filters,
        )
        top_chunks = self._reranker.rerank(request.question, candidates, limit=self._rerank_top_k)
        return await self._answer_generator.generate(request.question, top_chunks, expanded_queries)