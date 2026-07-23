from uuid import uuid4

from app.models.document import DocumentCreate, DocumentRead, SourceType, utc_now
from app.repositories.document_repository import DocumentRepository


class InMemoryDocumentRepository(DocumentRepository):
    def __init__(self) -> None:
        self._documents: list[DocumentRead] = []

    async def create(self, document: DocumentCreate) -> DocumentRead:
        stored = DocumentRead(
            id=str(uuid4()),
            ingested_at=utc_now(),
            **document.model_dump(),
        )
        self._documents.append(stored)
        return stored

    async def get(self, document_id: str) -> DocumentRead | None:
        return next((document for document in self._documents if document.id == document_id), None)

    async def list(
        self,
        source_type: SourceType | None = None,
        company_ticker: str | None = None,
    ) -> list[DocumentRead]:
        ticker = company_ticker.upper() if company_ticker else None
        return [
            document
            for document in self._documents
            if (source_type is None or document.source_type == source_type)
            and (ticker is None or document.company_ticker == ticker)
        ]
