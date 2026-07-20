# Financial QA Chatbot System

Learning-first implementation of a financial QA RAG system.

This repo currently implements stages 1-5:

- FastAPI backend skeleton
- Shared configuration
- MongoDB document model
- Mock document insert/list endpoints
- Mock Reuters/news ingestion with ticker linking
- Mock SEC filing ingestion for AAPL/MSFT 10-K and 10-Q documents
- MongoDB Change Streams publisher for document changes
- RabbitMQ document event queue and worker consumer
- Docker Compose for local services
- Minimal tests for health, document filtering, ingestion, CDC event publishing, and worker handling

## Stack

- Python 3.12
- FastAPI
- MongoDB
- RabbitMQ
- Qdrant is included in Docker Compose for later stages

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

You can also run the long-running CDC and worker services through Compose:

```powershell
docker compose up --build cdc worker
```

## Tests

```powershell
pytest
```

## Current Scope

The current code uses local mock data for Reuters/news and SEC filings. Stage 5 publishes MongoDB document changes into RabbitMQ and consumes them with a worker, but does not perform embedding, Qdrant indexing, or RAG retrieval yet. Those belong to later stages.
