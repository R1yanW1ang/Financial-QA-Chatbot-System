from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
from app.qa.service import FinancialQAService
from app.rag.answering import GroundedAnswerGenerator
from app.rag.embeddings import OpenAIEmbeddingModel
from app.rag.query_expansion import QueryExpander
from app.rag.reranking import CrossEncoderReranker
from app.rag.retrieval import VectorRetriever
from app.rag.self_query import SelfQueryExtractor
from app.rag.vector_store import QdrantVectorStore
from app.repositories.in_memory_document_repository import InMemoryDocumentRepository
from app.repositories.mongo_document_repository import MongoDocumentRepository


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    mongo_client = None

    try:
        mongo_client = create_mongo_client(settings)
        database = get_database(mongo_client, settings)
        app.state.document_repository = MongoDocumentRepository(database)
        app.state.storage_backend = "mongodb"
    except RuntimeError:
        app.state.document_repository = InMemoryDocumentRepository()
        app.state.storage_backend = "memory"

    embedding_model = OpenAIEmbeddingModel(model=settings.openai_embedding_model, dimension=settings.embedding_dimension)
    vector_store = QdrantVectorStore(
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_sec_filings_collection,
        vector_size=embedding_model.dimension,
        api_key=settings.qdrant_api_key,
        vector_name=settings.qdrant_vector_name,
        sparse_vector_name=settings.qdrant_sparse_vector_name,
    )
    app.state.qa_service = FinancialQAService(
        self_query_extractor=SelfQueryExtractor(model=settings.openai_query_model),
        query_expander=QueryExpander(model=settings.openai_query_model),
        retriever=VectorRetriever(
            vector_store=vector_store,
            embedding_model=embedding_model,
            candidate_limit=settings.retrieval_candidate_limit,
            rrf_k=settings.rrf_k,
        ),
        reranker=CrossEncoderReranker(model_name=settings.cross_encoder_reranker_model),
        answer_generator=GroundedAnswerGenerator(model=settings.openai_answer_model),
        rerank_top_k=settings.rerank_top_k,
    )

    yield

    if mongo_client is not None:
        mongo_client.close()


app = FastAPI(title="Financial QA Chatbot System", lifespan=lifespan)
app.include_router(router)