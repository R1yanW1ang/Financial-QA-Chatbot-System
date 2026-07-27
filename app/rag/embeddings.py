import hashlib
import math
from typing import Protocol


class EmbeddingModel(Protocol):
    @property
    def dimension(self) -> int:
        ...

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class HashEmbeddingModel:
    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(text) for text in texts]

    def _embed_text(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        tokens = text.casefold().split()
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


class OpenAIEmbeddingModel:
    def __init__(self, model: str = "text-embedding-3-small", dimension: int = 1536) -> None:
        self._model = model
        self._dimension = dimension
        try:
            from openai import AsyncOpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError("The openai package is required for OpenAI embeddings.") from exc
        self._client = AsyncOpenAI()

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(model=self._model, input=texts)
        vectors = [item.embedding for item in response.data]
        if len(vectors) != len(texts):
            raise RuntimeError(f"Embedding count mismatch: got {len(vectors)} for {len(texts)} texts.")
        return vectors
