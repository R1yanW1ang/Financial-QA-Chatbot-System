from typing import TYPE_CHECKING, Any

from app.models.document import DocumentCreate, DocumentRead, SourceType, utc_now
from app.repositories.document_repository import DocumentRepository

if TYPE_CHECKING:
    from motor.motor_asyncio import AsyncIOMotorDatabase
else:
    AsyncIOMotorDatabase = Any


class MongoDocumentRepository(DocumentRepository):
    def __init__(self, database: AsyncIOMotorDatabase) -> None:
        self._collection = database["documents"]

    async def create(self, document: DocumentCreate) -> DocumentRead:
        payload = document.model_dump(mode="json")
        payload["ingested_at"] = utc_now()

        result = await self._collection.insert_one(payload)
        stored = await self._collection.find_one({"_id": result.inserted_id})
        if stored is None:
            raise RuntimeError("Inserted document was not found in MongoDB.")
        return self._to_read_model(stored)

    async def get(self, document_id: str) -> DocumentRead | None:
        try:
            from bson import ObjectId
        except ModuleNotFoundError as exc:
            raise RuntimeError("The bson package is required for MongoDB ObjectId lookup.") from exc

        if not ObjectId.is_valid(document_id):
            return None

        stored = await self._collection.find_one({"_id": ObjectId(document_id)})
        return self._to_read_model(stored) if stored is not None else None

    async def list(
        self,
        source_type: SourceType | None = None,
        company_ticker: str | None = None,
    ) -> list[DocumentRead]:
        query: dict[str, Any] = {}
        if source_type is not None:
            query["source_type"] = source_type.value
        if company_ticker:
            query["company_ticker"] = company_ticker.upper()

        cursor = self._collection.find(query).sort("published_at", -1).limit(100)
        return [self._to_read_model(document) async for document in cursor]

    def _to_read_model(self, document: dict[str, Any]) -> DocumentRead:
        return DocumentRead(
            id=str(document["_id"]),
            source_type=document["source_type"],
            company_ticker=document["company_ticker"],
            title=document["title"],
            content=document["content"],
            published_at=document["published_at"],
            ingested_at=document["ingested_at"],
            url=document.get("url"),
        )
