# Financial QA Chatbot System

Learning-first implementation of a financial QA RAG system.

This repo currently implements stages 1-2:

- FastAPI backend skeleton
- Shared configuration
- MongoDB document model
- Mock document insert/list endpoints
- Docker Compose for local services
- Minimal tests for health and document filtering

## Stack

- Python 3.12
- FastAPI
- MongoDB
- RabbitMQ and Qdrant are included in Docker Compose for later stages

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

## Tests

```powershell
pytest
```

## Current Scope

The current code does not ingest real SEC/Reuters data, does not run CDC, and does not perform RAG retrieval yet. Those belong to later stages.
