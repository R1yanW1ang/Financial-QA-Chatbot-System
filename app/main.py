from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.db.mongo import create_mongo_client, get_database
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

    yield

    if mongo_client is not None:
        mongo_client.close()


app = FastAPI(title="Financial QA Chatbot System", lifespan=lifespan)
app.include_router(router)
