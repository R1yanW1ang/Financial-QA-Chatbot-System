from dataclasses import dataclass

from app.models.document import DocumentRead


@dataclass(frozen=True)
class DocumentChunk:
    document_id: str
    chunk_index: int
    text: str
    source_type: str
    company_ticker: str
    title: str
    url: str | None
    published_at: str


class TextChunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def split(self, document: DocumentRead) -> list[DocumentChunk]:
        text = " ".join(document.content.split())
        if not text:
            return []

        chunks: list[DocumentChunk] = []
        start = 0
        while start < len(text):
            end = min(start + self._chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        document_id=document.id,
                        chunk_index=len(chunks),
                        text=chunk_text,
                        source_type=str(document.source_type),
                        company_ticker=document.company_ticker,
                        title=document.title,
                        url=str(document.url) if document.url else None,
                        published_at=document.published_at.isoformat(),
                    )
                )
            if end == len(text):
                break
            start = end - self._chunk_overlap
        return chunks
