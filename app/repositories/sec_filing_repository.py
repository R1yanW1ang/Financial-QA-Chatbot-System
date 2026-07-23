from typing import TYPE_CHECKING, Any

from app.models.sec_filing import FilingProcessingStatus, SecFilingCreate, SecFilingRead, utc_now

if TYPE_CHECKING:
    from motor.motor_asyncio import AsyncIOMotorDatabase
else:
    AsyncIOMotorDatabase = Any


class MongoSecFilingRepository:
    def __init__(self, database: AsyncIOMotorDatabase, collection_name: str = "sec_filings") -> None:
        self._collection = database[collection_name]

    async def ensure_indexes(self) -> None:
        await self._collection.create_index("accession_number", unique=True)
        await self._collection.create_index([("company_ticker", 1), ("form_type", 1), ("filing_date", -1)])
        await self._collection.create_index("status")

    async def create_if_absent(self, filing: SecFilingCreate) -> tuple[SecFilingRead, bool]:
        payload = filing.model_dump(mode="json")
        now = utc_now()
        payload["created_at"] = now
        payload["updated_at"] = now

        try:
            result = await self._collection.insert_one(payload)
            stored = await self._collection.find_one({"_id": result.inserted_id})
            if stored is None:
                raise RuntimeError("Inserted SEC filing was not found in MongoDB.")
            return self._to_read_model(stored), True
        except Exception as exc:
            if exc.__class__.__name__ != "DuplicateKeyError":
                raise
            existing = await self.get_by_accession_number(filing.accession_number)
            if existing is None:
                raise RuntimeError("Duplicate SEC filing exists but could not be loaded.") from exc
            return existing, False

    async def get(self, filing_id: str) -> SecFilingRead | None:
        try:
            from bson import ObjectId
        except ModuleNotFoundError as exc:
            raise RuntimeError("The bson package is required for MongoDB ObjectId lookup.") from exc

        if not ObjectId.is_valid(filing_id):
            return None
        stored = await self._collection.find_one({"_id": ObjectId(filing_id)})
        return self._to_read_model(stored) if stored is not None else None

    async def get_by_accession_number(self, accession_number: str) -> SecFilingRead | None:
        stored = await self._collection.find_one({"accession_number": accession_number})
        return self._to_read_model(stored) if stored is not None else None

    async def update_status(
        self,
        filing_id: str,
        status: FilingProcessingStatus,
        *,
        last_error: str | None = None,
        increment_retry: bool = False,
        items_s3_url: str | None = None,
    ) -> None:
        try:
            from bson import ObjectId
        except ModuleNotFoundError as exc:
            raise RuntimeError("The bson package is required for MongoDB ObjectId lookup.") from exc

        if not ObjectId.is_valid(filing_id):
            raise ValueError(f"Invalid filing id: {filing_id}")

        update: dict[str, Any] = {
            "$set": {
                "status": status.value,
                "updated_at": utc_now(),
                "last_error": last_error,
            }
        }
        if status == FilingProcessingStatus.COMPLETED:
            update["$set"]["completed_at"] = utc_now()
        if items_s3_url is not None:
            update["$set"]["items_s3_url"] = items_s3_url
        if increment_retry:
            update["$inc"] = {"retry_count": 1}

        await self._collection.update_one({"_id": ObjectId(filing_id)}, update)

    def _to_read_model(self, document: dict[str, Any]) -> SecFilingRead:
        return SecFilingRead(
            id=str(document["_id"]),
            accession_number=document["accession_number"],
            company_ticker=document["company_ticker"],
            company_name=document["company_name"],
            cik=document["cik"],
            form_type=document["form_type"],
            filing_year=document["filing_year"],
            filing_period=document["filing_period"],
            filing_date=document["filing_date"],
            report_date=document.get("report_date"),
            edgar_url=document["edgar_url"],
            raw_s3_url=document["raw_s3_url"],
            items_s3_url=document.get("items_s3_url"),
            status=document["status"],
            retry_count=document.get("retry_count", 0),
            last_error=document.get("last_error"),
            created_at=document["created_at"],
            updated_at=document["updated_at"],
            completed_at=document.get("completed_at"),
        )


