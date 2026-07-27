import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from llama_cloud import AsyncLlamaCloud
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from app.core.config import Settings
from app.models.sec_filing import FilingProcessingStatus, SecFilingRead
from app.repositories.sec_filing_repository import MongoSecFilingRepository
from app.storage.minio_store import MinioObjectStore
from app.processing.chunking import build_chunks
from app.rag.sparse import SparseTextEncoder


class SecFilingProcessingPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        repository: MongoSecFilingRepository,
        object_store: MinioObjectStore,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._object_store = object_store
        self._llamaparse = AsyncLlamaCloud()
        self._openai = AsyncOpenAI()
        self._qdrant = AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        self._sparse_encoder = SparseTextEncoder()

    async def close(self) -> None:
        await self._qdrant.close()

    async def process(self, filing_id: str) -> None:
        filing = await self._repository.get(filing_id)
        if filing is None:
            raise ValueError(f"SEC filing not found: {filing_id}")
        if filing.status == FilingProcessingStatus.COMPLETED:
            print(f"skip_completed filing_id={filing.id} accession_number={filing.accession_number}")
            return
        if filing.retry_count >= self._settings.filing_max_retry_count:
            print(
                "skip_retry_limit "
                f"filing_id={filing.id} accession_number={filing.accession_number} retry_count={filing.retry_count}"
            )
            return

        try:
            await self._repository.update_status(filing.id, FilingProcessingStatus.DOWNLOADING)
            raw_bytes = self._object_store.download_bytes(filing.raw_s3_url)

            await self._repository.update_status(filing.id, FilingProcessingStatus.PARSING)
            items = await self._parse_items(raw_bytes, filing)
            items_s3_url = self._object_store.upload_bytes(
                object_name=self._items_object_name(filing),
                data=json.dumps(items, ensure_ascii=False, indent=2).encode("utf-8"),
                content_type="application/json",
            )

            chunks = build_chunks(items, max_narrative_tokens=700, max_table_rows=12)
            await self._repository.update_status(filing.id, FilingProcessingStatus.EMBEDDING, items_s3_url=items_s3_url)
            await self._upsert_chunks(filing, chunks)
            await self._repository.update_status(filing.id, FilingProcessingStatus.COMPLETED, items_s3_url=items_s3_url)
            print(f"processed filing_id={filing.id} accession_number={filing.accession_number} chunks={len(chunks)}")
        except Exception as exc:
            await self._repository.update_status(
                filing.id,
                FilingProcessingStatus.FAILED,
                last_error=str(exc),
                increment_retry=True,
            )
            raise

    async def _parse_items(self, raw_bytes: bytes, filing: SecFilingRead) -> list[dict[str, Any]]:
        with NamedTemporaryFile(suffix=".htm", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(raw_bytes)

        try:
            uploaded = await self._llamaparse.files.create(file=str(temp_path), purpose="parse")
            result = await self._llamaparse.parsing.parse(
                file_id=uploaded.id,
                tier="agentic",
                version="latest",
                input_options={
                    "html": {
                        "make_all_elements_visible": False,
                        "remove_navigation_elements": True,
                        "remove_fixed_elements": True,
                    }
                },
                output_options={
                    "markdown": {
                        "tables": {
                            "output_tables_as_markdown": True,
                            "merge_continued_tables": True,
                        }
                    }
                },
                expand=["items"],
            )
            ordered_items: list[dict[str, Any]] = []
            for page in result.items.pages:
                page_number = getattr(page, "page_number", None)
                for index, item in enumerate(page.items):
                    item_type = getattr(item, "type", None)
                    ordered_items.append(
                        {
                            "page_number": page_number,
                            "item_index": index,
                            "type": item_type,
                            "text": getattr(item, "text", None),
                            "md": getattr(item, "md", None),
                            "rows": getattr(item, "rows", None) if item_type == "table" else None,
                            "csv": getattr(item, "csv", None) if item_type == "table" else None,
                            "html": getattr(item, "html", None) if item_type == "table" else None,
                        }
                    )
            return ordered_items
        finally:
            temp_path.unlink(missing_ok=True)

    async def _upsert_chunks(self, filing: SecFilingRead, chunks: list[dict[str, Any]]) -> None:
        await self._ensure_qdrant_collection()
        for start in range(0, len(chunks), 32):
            batch = chunks[start : start + 32]
            texts = [chunk["text"] for chunk in batch]
            embeddings = await self._embed(texts)
            points = [
                models.PointStruct(
                    id=self._point_id(filing, chunk),
                    vector=self._point_vectors(vector, chunk["text"]),
                    payload=self._payload(filing, chunk),
                )
                for chunk, vector in zip(batch, embeddings, strict=True)
            ]
            await self._qdrant.upsert(collection_name=self._settings.qdrant_sec_filings_collection, points=points)

    def _point_vectors(self, dense_vector: list[float], text: str) -> dict[str, Any]:
        indices, values = self._sparse_encoder.encode(text)
        return {
            self._settings.qdrant_vector_name: dense_vector,
            self._settings.qdrant_sparse_vector_name: models.SparseVector(indices=indices, values=values),
        }
    async def _embed(self, texts: list[str]) -> list[list[float]]:
        response = await self._openai.embeddings.create(model=self._settings.openai_embedding_model, input=texts)
        return [item.embedding for item in response.data]

    async def _ensure_qdrant_collection(self) -> None:
        collections = await self._qdrant.get_collections()
        existing = {collection.name for collection in collections.collections}
        if self._settings.qdrant_sec_filings_collection in existing:
            await self._qdrant.update_collection(
                collection_name=self._settings.qdrant_sec_filings_collection,
                sparse_vectors_config={
                    self._settings.qdrant_sparse_vector_name: models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=True),
                        modifier=models.Modifier.IDF,
                    )
                },
            )
            return
        await self._qdrant.create_collection(
            collection_name=self._settings.qdrant_sec_filings_collection,
            vectors_config={
                self._settings.qdrant_vector_name: models.VectorParams(
                    size=self._settings.embedding_dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                self._settings.qdrant_sparse_vector_name: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=True),
                    modifier=models.Modifier.IDF,
                )
            },
        )

    def _payload(self, filing: SecFilingRead, chunk: dict[str, Any]) -> dict[str, Any]:
        metadata = chunk["metadata"]
        payload = {
            "doc_id": filing.id,
            "text": chunk["text"],
            "accession_number": filing.accession_number,
            "company_ticker": filing.company_ticker,
            "company_name": filing.company_name,
            "cik": filing.cik,
            "form_type": filing.form_type,
            "filing_year": filing.filing_year,
            "filing_period": filing.filing_period,
            "filing_date": filing.filing_date.isoformat(),
            "report_date": filing.report_date.isoformat() if filing.report_date else None,
            "chunk_id": metadata.get("chunk_id"),
            "chunk_type": metadata.get("chunk_type"),
            "section": metadata.get("section"),
            "section_type": self._section_type(str(metadata.get("section") or "")),
            "pages": metadata.get("pages", []),
            "approx_tokens": metadata.get("approx_tokens"),
        }
        for optional_key in ("table_title", "row_start", "row_end", "row_count", "column_count"):
            if optional_key in metadata:
                payload[optional_key] = metadata[optional_key]
        return payload

    def _point_id(self, filing: SecFilingRead, chunk: dict[str, Any]) -> str:
        import uuid

        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{filing.accession_number}:{chunk['metadata']['chunk_id']}"))

    def _items_object_name(self, filing: SecFilingRead) -> str:
        return f"sec-filings/{filing.company_ticker}/{filing.filing_year}/{filing.accession_number}/items.json"

    def _section_type(self, section: str) -> str:
        normalized = section.casefold()
        if "financial statement" in normalized or "statements of" in normalized:
            return "financial_statement"
        if "risk factor" in normalized:
            return "risk_factor"
        if "management" in normalized or "liquidity" in normalized:
            return "mdna"
        if "note" in normalized:
            return "note"
        return "other"



