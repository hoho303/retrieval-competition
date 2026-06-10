# from requests.packages.urllib3.util.retry import Retry
import os
from threading import Lock
from typing import Any, Self

import httpx
from dotenv import load_dotenv
from loguru import logger

load_dotenv()


class ModelClient:
    _instance = None
    _lock = Lock()

    BASE_URL = os.getenv("EMBED_URL")
    MODEL_NAME = os.getenv("EMBED_MODEL_NAME")

    def __init__(self, base_url: str | None = BASE_URL, model_name: str | None = MODEL_NAME, timeout: int = 30):
        # 192.168.150.78  torchserve
        self.base_url = base_url
        self.timeout = timeout
        self.model_name = model_name

        limits = httpx.Limits(max_keepalive_connections=20, max_connections=20)
        transport = httpx.AsyncHTTPTransport(retries=5)

        self.client = httpx.AsyncClient(transport=transport, limits=limits, timeout=self.timeout)

        logger.info("ModelClient initialized for worker process")

    @classmethod
    def get_instance(cls) -> Self:
        # Mỗi worker process sẽ có instance riêng
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    async def moderation_image(self, image: bytes) -> dict[str, Any]:
        """Rerank texts"""
        url = f"{self.base_url}/{self.model_name}/infer"
        # url = f"http://192.168.150.78:3000/predictions/moderator_bds"
        response = await self.client.post(
            url,
            content=image,
            headers={"Content-Type": "application/octet-stream"},
        )
        response.raise_for_status()
        return response.json()

    async def encode(self, texts: list[str] | dict[str, Any]) -> dict[str, Any]:
        """Encode texts"""
        url = f"{self.base_url}/{self.model_name}/infer"
        response = await self.client.post(url, json=texts)
        response.raise_for_status()
        return response.json()

    async def close(self) -> None:
        """Close session when done"""
        await self.client.aclose()


class BgeM3ModelClient(ModelClient):
    BASE_URL = os.getenv("EMBED_URL")
    MODEL_NAME = os.getenv("BGE_EMBED_MODEL_NAME")

    _instance = None
    _lock = Lock()

    def __init__(self, base_url: str | None = BASE_URL, model_name: str | None = MODEL_NAME, timeout: int = 30):
        # 192.168.150.78  torchserve
        self.base_url = base_url
        self.timeout = timeout
        self.model_name = model_name

        limits = httpx.Limits(max_keepalive_connections=20, max_connections=20)
        transport = httpx.AsyncHTTPTransport(retries=3)
        self.client = httpx.Client(limits=limits, timeout=self.timeout)
        self.async_client = httpx.AsyncClient(transport=transport, limits=limits, timeout=self.timeout)

        logger.info("ModelClient initialized for worker process")

    @classmethod
    def get_instance(cls) -> Self:
        # Mỗi worker process sẽ có instance riêng
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    async def moderation_image(self, image: bytes) -> dict[str, Any]:
        """Rerank texts"""
        url = f"{self.base_url}/{self.model_name}/infer"
        # url = f"http://192.168.150.78:3000/predictions/moderator_bds"
        response = await self.client.post(
            url,
            content=image,
            headers={"Content-Type": "application/octet-stream"},
        )
        response.raise_for_status()
        return response.json()

    async def encode_async(self, texts: list[str] | dict[str, Any]) -> dict[str, Any]:
        """Encode texts"""
        url = f"{self.base_url}/{self.model_name}/infer"
        response = await self.async_client.post(url, json=texts)
        response.raise_for_status()
        return response.json()

    def encode(self, texts: list[str] | dict[str, Any]) -> dict[str, Any]:
        """Encode texts"""
        url = f"{self.base_url}/{self.model_name}/infer"
        response = self.client.post(url, json=texts)
        response.raise_for_status()
        return response.json()

    async def close(self) -> None:
        """Close session when done"""
        await self.client.aclose()

class BgeM3RerankerModelClient(ModelClient):
    BASE_URL = os.getenv("EMBED_URL")
    MODEL_NAME = os.getenv("BGE_RERANK_MODEL_NAME")
    TIMEOUT = int(os.getenv("BGE_RERANK_TIMEOUT", 120))

    _instance = None
    _lock = Lock()

    def __init__(self, base_url: str | None = BASE_URL, model_name: str | None = MODEL_NAME, timeout: int = TIMEOUT):
        # 192.168.150.78  torchserve
        self.base_url = base_url
        self.timeout = timeout
        self.model_name = model_name

        limits = httpx.Limits(max_keepalive_connections=20, max_connections=20)
        transport = httpx.AsyncHTTPTransport(retries=3)
        self.client = httpx.Client(limits=limits, timeout=self.timeout)
        self.async_client = httpx.AsyncClient(transport=transport, limits=limits, timeout=self.timeout)

        logger.info("ModelClient initialized for worker process")

    @classmethod
    def get_instance(cls) -> Self:
        # Mỗi worker process sẽ có instance riêng
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    async def rerank_async(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Rerank texts"""
        url = f"{self.base_url}/{self.model_name}/infer"
        response = await self.async_client.post(url, json=payload)
        response.raise_for_status()
        return response.json()

    async def close(self) -> None:
        """Close session when done"""
        await self.client.aclose()
