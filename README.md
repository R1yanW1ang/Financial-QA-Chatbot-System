# Financial QA Chatbot System

Learning-first implementation of a financial QA RAG system.

This repo currently implements stages 1-8:

- FastAPI backend skeleton
- Shared configuration
- MongoDB document model
- Mock document insert/list endpoints
- Mock Reuters/news ingestion with ticker linking
- Mock SEC filing ingestion for AAPL/MSFT 10-K and 10-Q documents
- MongoDB Change Streams publisher for document changes
- RabbitMQ document event queue and worker consumer
- Document chunking, local embedding generation, and Qdrant vector upsert
- `/ask` API with query expansion, vector retrieval, reranking, citations, and grounded answer generation
- Docker Compose for local services
- Minimal tests for health, document filtering, ingestion, CDC events, embedding indexing, retrieval, reranking, citations, and answer grounding

## Stack

- Python 3.12
- FastAPI
- MongoDB
- RabbitMQ
- Qdrant

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
docker compose up -d mongo rabbitmq qdrant
uvicorn app.main:app --reload
```

Check the API:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

Insert a mock document:

```powershell
Invoke-RestMethod `
  -Method Post `
  -ContentType "application/json" `
  -Uri http://localhost:8000/documents/mock `
  -Body '{"source_type":"news","company_ticker":"AAPL","title":"Apple earnings update","content":"Apple reported stronger services revenue.","published_at":"2026-07-19T12:00:00Z","url":"https://example.com/apple"}'
```

Filter documents:

```powershell
Invoke-RestMethod "http://localhost:8000/documents?source_type=news&company_ticker=AAPL"
```

Ingest local mock news:

```powershell
python -m app.ingestion.news_mock
```

Ingest local mock SEC filings:

```powershell
python -m app.ingestion.sec_filings_mock --ticker AAPL --ticker MSFT
```

## Stage 5 CDC Flow

Start MongoDB and RabbitMQ:

```powershell
docker compose up -d mongo rabbitmq
```

Run the MongoDB Change Streams publisher in one terminal:

```powershell
python -m app.cdc.mongo_change_stream
```

Run the RabbitMQ worker in another terminal:

```powershell
python -m app.worker.main
```

Insert a document from a third terminal:

```powershell
python -m app.ingestion.sec_filings_mock --ticker AAPL
```

The CDC process should print `published_document_event`, and the worker should print `worker_received_document_event`.

## Stage 6 Embedding Flow

Stage 6 extends the worker. After it receives a document event, it fetches the full document from MongoDB, splits the content into chunks, generates deterministic local embeddings, and upserts chunk vectors into the Qdrant collection named `sec_filings`.

Run the full indexing chain:

```powershell
docker compose up --build mongo rabbitmq qdrant cdc worker
```

Then insert a document:

```powershell
python -m app.ingestion.sec_filings_mock --ticker AAPL
```

The worker should print `worker_upserted_embeddings` with the number of chunks written.

## Stage 7-8 QA Flow

Stage 7 adds retrieval through `/ask`: the API expands the question, embeds expanded queries, searches Qdrant for the top candidate chunks, and reranks the best five chunks.

Stage 8 adds grounded answer generation: the response is built only from retrieved chunks, includes citation metadata, prioritizes SEC filings when SEC and news evidence both exist, marks news-only answers as low confidence, and refuses to answer when no evidence is retrieved.

After indexing some documents, start the API:

```powershell
uvicorn app.main:app --reload
```

Ask a question:

```powershell
Invoke-RestMethod `
  -Method Post `
  -ContentType "application/json" `
  -Uri http://localhost:8000/ask `
  -Body '{"question":"What drove Apple revenue growth?","company_ticker":"AAPL"}'
```

The response includes `answer`, `citations`, `source_types`, `confidence`, `expanded_queries`, and `retrieved_chunks`.

## Tests

```powershell
pytest
```

## Current Scope

The current code uses local mock data and deterministic local embeddings so the full learning pipeline is repeatable. The answer generator is rule-based and grounded in retrieved chunks; it does not call an external LLM yet. Production hardening, richer query expansion, a learned reranker, real Reuters/SEC ingestion, and LLM-based answer synthesis can be added after this baseline is stable.

