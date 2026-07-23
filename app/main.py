from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
from app.qa.service import FinancialQAService
from app.rag.answering import GroundedAnswerGenerator
from app.rag.embeddings import HashEmbeddingModel
from app.rag.query_expansion import QueryExpander
from app.rag.reranking import KeywordReranker
from app.rag.retrieval import VectorRetriever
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

    embedding_model = HashEmbeddingModel(dimension=settings.embedding_dimension)
    vector_store = QdrantVectorStore(
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_sec_filings_collection,
        vector_size=embedding_model.dimension,
    )
    app.state.qa_service = FinancialQAService(
        query_expander=QueryExpander(),
        retriever=VectorRetriever(
            vector_store=vector_store,
            embedding_model=embedding_model,
            candidate_limit=settings.retrieval_candidate_limit,
        ),
        reranker=KeywordReranker(),
        answer_generator=GroundedAnswerGenerator(),
        rerank_top_k=settings.rerank_top_k,
    )

    yield

    if mongo_client is not None:
        mongo_client.close()


app = FastAPI(title="Financial QA Chatbot System", lifespan=lifespan)
app.include_router(router)

