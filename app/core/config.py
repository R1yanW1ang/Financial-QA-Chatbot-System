from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Financial QA Chatbot System"
    app_env: str = "local"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "financial_qa"
    mongodb_sec_filings_collection: str = "sec_filings"

    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    rabbitmq_sec_filing_tasks_queue: str = "sec_filing_tasks"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_sec_filings_collection: str = "sec_filings"
    qdrant_vector_name: str = "text-embedding-3-small"
    qdrant_sparse_vector_name: str = "BM25"
    embedding_dimension: int = 1536
    openai_embedding_model: str = "text-embedding-3-small"
    openai_answer_model: str | None = "gpt-4o-mini"
    openai_query_model: str | None = "gpt-4o-mini"
    cross_encoder_reranker_model: str | None = "BAAI/bge-reranker-base"

    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_candidate_limit: int = 30
    rerank_top_k: int = 5
    rrf_k: int = 60

    minio_endpoint_url: str = "http://localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket_name: str = "financial-filings"
    minio_secure: bool = False

    sec_company_ticker: str = "AAPL"
    sec_company_name: str = "Apple Inc."
    sec_company_cik: str = "0000320193"
    sec_target_year: int = 2026
    sec_target_form_type: str = "10-Q"
    sec_user_agent: str = "Financial QA Chatbot System contact@example.com"

    filing_max_retry_count: int = 3

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()




