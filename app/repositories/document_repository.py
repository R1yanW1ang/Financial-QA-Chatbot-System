from typing import Protocol

from app.models.document import DocumentCreate, DocumentRead, SourceType


class DocumentRepository(Protocol):
    async def create(self, document: DocumentCreate) -> DocumentRead:
        ...

    async def get(self, document_id: str) -> DocumentRead | None:
        ...

    async def list(
        self,
        source_type: SourceType | None = None,
        company_ticker: str | None = None,
    ) -> list[DocumentRead]:
        ...
