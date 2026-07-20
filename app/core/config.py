from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Financial QA Chatbot System"
    app_env: str = "local"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "financial_qa"

    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    rabbitmq_document_events_queue: str = "document_events"
    qdrant_url: str = "http://localhost:6333"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()

