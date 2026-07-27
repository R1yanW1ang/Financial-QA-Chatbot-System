import argparse
import asyncio
import os
import uuid
from typing import Any

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from app.rag.sparse import SparseTextEncoder


DEFAULT_COLLECTION = "sec_filings"
DEFAULT_VECTOR_NAME = "text-embedding-3-small"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIMENSION = 1536
DEFAULT_SPARSE_VECTOR_NAME = "BM25"


def chunk_filter(args: argparse.Namespace) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    if args.company_ticker:
        filters["source.company_ticker"] = args.company_ticker.strip().upper()
    if args.accession_number:
        filters["source.accession_number"] = args.accession_number.strip()
    if args.form_type:
        filters["source.form_type"] = args.form_type.strip()
    if args.filing_period:
        filters["source.filing_period"] = args.filing_period.strip()
    return filters


def qdrant_point_id(chunk: dict[str, Any]) -> str:
    source = chunk.get("source", {})
    metadata = chunk.get("metadata", {})
    accession_number = source.get("accession_number", "unknown-accession")
    chunk_id = metadata.get("chunk_id", str(chunk.get("_id")))
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{accession_number}:{chunk_id}"))


def qdrant_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    source = chunk.get("source", {})
    metadata = chunk.get("metadata", {})

    payload = {
        "mongo_id": str(chunk.get("_id")),
        "text": chunk.get("text", ""),
        "company_ticker": source.get("company_ticker"),
        "company_name": source.get("company_name"),
        "form_type": source.get("form_type"),
        "filing_period": source.get("filing_period"),
        "accession_number": source.get("accession_number"),
        "source_file": source.get("source_file"),
        "chunk_id": metadata.get("chunk_id"),
        "chunk_type": metadata.get("chunk_type"),
        "pages": metadata.get("pages", []),
        "section": metadata.get("section"),
        "approx_tokens": metadata.get("approx_tokens"),
    }

    for optional_key in ("table_title", "row_start", "row_end", "row_count", "column_count"):
        if optional_key in metadata:
            payload[optional_key] = metadata[optional_key]

    return payload


async def fetch_chunks(
    *,
    mongo_collection: Any,
    query: dict[str, Any],
    limit: int | None,
) -> list[dict[str, Any]]:
    cursor = mongo_collection.find(query).sort("metadata.chunk_id", 1)
    if limit:
        cursor = cursor.limit(limit)
    return [chunk async for chunk in cursor]


async def embed_texts(
    *,
    client: AsyncOpenAI,
    model: str,
    texts: list[str],
) -> list[list[float]]:
    response = await client.embeddings.create(model=model, input=texts)
    vectors = [item.embedding for item in response.data]
    if len(vectors) != len(texts):
        raise RuntimeError(f"Embedding count mismatch: got {len(vectors)} for {len(texts)} texts.")
    return vectors


async def ensure_qdrant_collection(
    *,
    client: AsyncQdrantClient,
    collection_name: str,
    vector_name: str,
    vector_size: int,
    create_if_missing: bool,
    sparse_vector_name: str,
) -> None:
    collections = await client.get_collections()
    existing = {collection.name for collection in collections.collections}
    if collection_name in existing:
        return

    if not create_if_missing:
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' does not exist. Create it first or pass --create-if-missing."
        )

    await client.create_collection(
        collection_name=collection_name,
        vectors_config={
            vector_name: models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            sparse_vector_name: models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=True),
                modifier=models.Modifier.IDF,
            )
        },
    )


async def index_chunks(args: argparse.Namespace) -> None:
    load_dotenv()

    openai_api_key = os.getenv("OPENAI_API_KEY")
    mongodb_uri = os.getenv("MONGODB_URI")
    mongodb_database = os.getenv("MONGODB_DATABASE", "financial_qa")
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection = os.getenv("QDRANT_SEC_FILINGS_COLLECTION", DEFAULT_COLLECTION)
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    vector_name = os.getenv("QDRANT_VECTOR_NAME", DEFAULT_VECTOR_NAME)
    vector_size = int(os.getenv("EMBEDDING_DIMENSION", str(DEFAULT_EMBEDDING_DIMENSION)))
    sparse_vector_name = os.getenv("QDRANT_SPARSE_VECTOR_NAME", DEFAULT_SPARSE_VECTOR_NAME)
    sparse_encoder = SparseTextEncoder()

    if not mongodb_uri:
        raise RuntimeError("MONGODB_URI is not set in .env.")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in .env.")

    mongo_client = AsyncIOMotorClient(mongodb_uri)
    qdrant_client = AsyncQdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))
    openai_client = AsyncOpenAI(api_key=openai_api_key)

    try:
        mongo_collection = mongo_client[mongodb_database][args.mongo_collection]
        query = chunk_filter(args)
        chunks = await fetch_chunks(mongo_collection=mongo_collection, query=query, limit=args.limit)
        if not chunks:
            print("No chunks matched the MongoDB query.")
            return

        await ensure_qdrant_collection(
            client=qdrant_client,
            collection_name=qdrant_collection,
            vector_name=vector_name,
            vector_size=vector_size,
            create_if_missing=args.create_if_missing,
            sparse_vector_name=sparse_vector_name,
        )

        inserted = 0
        for start in range(0, len(chunks), args.batch_size):
            batch = chunks[start : start + args.batch_size]
            texts = [str(chunk.get("text", "")) for chunk in batch]
            vectors = await embed_texts(client=openai_client, model=embedding_model, texts=texts)

            points = []
            for chunk, vector in zip(batch, vectors, strict=True):
                indices, values = sparse_encoder.encode(str(chunk.get("text", "")))
                points.append(
                    models.PointStruct(
                        id=qdrant_point_id(chunk),
                        vector={
                            vector_name: vector,
                            sparse_vector_name: models.SparseVector(indices=indices, values=values),
                        },
                        payload=qdrant_payload(chunk),
                    )
                )
            await qdrant_client.upsert(collection_name=qdrant_collection, points=points)
            inserted += len(points)
            print(f"upserted_batch={len(points)} total={inserted}/{len(chunks)}")

        print(f"mongo_database={mongodb_database}")
        print(f"mongo_collection={args.mongo_collection}")
        print(f"qdrant_url={qdrant_url}")
        print(f"qdrant_collection={qdrant_collection}")
        print(f"vector_name={vector_name}")
        print(f"sparse_vector_name={sparse_vector_name}")
        print(f"embedding_model={embedding_model}")
        print(f"upserted={inserted}")
    finally:
        mongo_client.close()
        await qdrant_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed MongoDB chunks with OpenAI and upsert them into Qdrant.")
    parser.add_argument("--mongo-collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--company-ticker")
    parser.add_argument("--accession-number")
    parser.add_argument("--form-type")
    parser.add_argument("--filing-period")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--create-if-missing", action="store_true")
    args = parser.parse_args()

    asyncio.run(index_chunks(args))


if __name__ == "__main__":
    main()



