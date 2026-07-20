from typing import TYPE_CHECKING, Any

from app.core.config import Settings

if TYPE_CHECKING:
    from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
else:
    AsyncIOMotorClient = Any
    AsyncIOMotorDatabase = Any


def create_mongo_client(settings: Settings) -> AsyncIOMotorClient:
    try:
        from motor.motor_asyncio import AsyncIOMotorClient as MotorClient
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The 'motor' package is required for MongoDB. "
            "Run 'pip install -r requirements.txt' to enable persistent storage."
        ) from exc

    return MotorClient(settings.mongodb_uri)


def get_database(client: AsyncIOMotorClient, settings: Settings) -> AsyncIOMotorDatabase:
    return client[settings.mongodb_database]
