from pydantic import BaseModel

from app.messaging.events import DocumentChangeEvent
from app.rag.chunking import TextChunker
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import VectorStore
from app.repositories.document_repository import DocumentRepository


class DocumentEmbeddingResult(BaseModel):
    document_id: str
    chunks_upserted: int
    skipped: bool = False
    reason: str | None = None


class DocumentEmbeddingProcessor:
    def __init__(
        self,
        repository: DocumentRepository,
        chunker: TextChunker,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
    ) -> None:
        self._repository = repository
        self._chunker = chunker
        self._embedding_model = embedding_model
        self._vector_store = vector_store

    async def process_event(self, event: DocumentChangeEvent) -> DocumentEmbeddingResult:
        if event.operation_type not in {"insert", "update", "replace"}:
            return DocumentEmbeddingResult(
                document_id=event.document_id,
                chunks_upserted=0,
                skipped=True,
                reason=f"unsupported operation {event.operation_type}",
            )

        document = await self._repository.get(event.document_id)
        if document is None:
            return DocumentEmbeddingResult(
                document_id=event.document_id,
                chunks_upserted=0,
                skipped=True,
                reason="document not found",
            )

        chunks = self._chunker.split(document)
        if not chunks:
            return DocumentEmbeddingResult(
                document_id=event.document_id,
                chunks_upserted=0,
                skipped=True,
                reason="document had no chunkable content",
            )

        vectors = await self._embedding_model.embed_texts([chunk.text for chunk in chunks])
        await self._vector_store.upsert_chunks(chunks, vectors)
        return DocumentEmbeddingResult(document_id=event.document_id, chunks_upserted=len(chunks))
