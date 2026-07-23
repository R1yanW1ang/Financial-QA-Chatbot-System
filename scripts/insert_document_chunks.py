import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "document_chunks.json"
DEFAULT_COLLECTION = "sec_filings"


def load_chunks(path: Path) -> list[dict[str, Any]]:
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list):
        raise ValueError("Input JSON must be a list of chunk documents.")
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at index {index} is not an object.")
        if not chunk.get("text"):
            raise ValueError(f"Chunk at index {index} is missing text.")
        if not isinstance(chunk.get("metadata"), dict):
            raise ValueError(f"Chunk at index {index} is missing metadata.")
        if not isinstance(chunk.get("source"), dict):
            raise ValueError(f"Chunk at index {index} is missing source.")
    return chunks


async def insert_chunks(
    *,
    input_path: Path,
    collection_name: str,
    replace_source: bool,
) -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    mongodb_uri = os.getenv("MONGODB_URI")
    mongodb_database = os.getenv("MONGODB_DATABASE", "financial_qa")
    if not mongodb_uri:
        raise RuntimeError("MONGODB_URI is not set in .env.")

    chunks = load_chunks(input_path)
    client = AsyncIOMotorClient(mongodb_uri)
    try:
        collection = client[mongodb_database][collection_name]

        if replace_source and chunks:
            source = chunks[0]["source"]
            accession_number = source.get("accession_number")
            company_ticker = source.get("company_ticker")
            if not accession_number or not company_ticker:
                raise ValueError("replace_source requires source.accession_number and source.company_ticker.")
            delete_result = await collection.delete_many(
                {
                    "source.accession_number": accession_number,
                    "source.company_ticker": company_ticker,
                }
            )
            print(f"deleted_existing={delete_result.deleted_count}")

        insert_result = await collection.insert_many(chunks)
        print(f"database={mongodb_database}")
        print(f"collection={collection_name}")
        print(f"inserted={len(insert_result.inserted_ids)}")
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Insert document chunks JSON into MongoDB.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--replace-source",
        action="store_true",
        help="Delete existing chunks with the same source company_ticker and accession_number before inserting.",
    )
    args = parser.parse_args()

    asyncio.run(
        insert_chunks(
            input_path=args.input,
            collection_name=args.collection,
            replace_source=args.replace_source,
        )
    )


if __name__ == "__main__":
    main()

