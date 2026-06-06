"""
Chat Model Module — LLM communication layer via a centralized Router API Service.

Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │  ChatModelFactory  (Factory Pattern)                    │
    │    ↳ creates concrete strategy by provider name         │
    └──────────────┬──────────────────────────────────────────┘
                   │
    ┌──────────────▼──────────────────────────────────────────┐
    │  Base (ABC — Strategy interface)                        │
    │    • chat()           — asynchronous response           │
    │    • chat_streamly()  — asynchronous streaming          │
    ├─────────────────────────────────────────────────────────┤
    │  OpenAIChat           (Strategy — default)              │
    │  GeminiChat           (Strategy — gemini)               │
    │  OllamaChat           (Strategy — ollama)               │
    │  VLLMChat             (Strategy — vllm)                 │
    └─────────────────────────────────────────────────────────┘

All providers talk to the **same** Router API Service whose endpoint is
``POST /v1/responses`` and expects models in ``provider/model`` format.
The OpenAI Python client is reused because the router is Responses-compatible.

Environment variables:
    LLM_ROUTER_BASE_URL  — e.g. ``http://llm-router:8000/v1``
    LLM_ROUTER_API_KEY   — API key for the router (default: ``"no-key"``)
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from typing import (
    Any,
)

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Value Objects
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LLMResult:
    """Immutable wrapper around a responses API response."""

    content: str
    """The assistant's reply text."""

    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    finish_reason: str | None = None
    raw: dict[str, Any] | None = field(default=None, repr=False)

    def __bool__(self) -> bool:
        return bool(self.content)


# ──────────────────────────────────────────────────────────────────────────────
# Abstract Base — Strategy interface
# ──────────────────────────────────────────────────────────────────────────────


class Base(ABC):
    """
    Strategy interface for every LLM provider using the Responses API.

    Subclasses only need to override ``chat`` and ``chat_streamly`` if they want
    provider-specific pre-/post-processing.  The default implementations already
    work for any Responses-compatible router.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        default_temperature: float = 0.7,
        default_max_tokens: int = 4096,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self._model_name = model_name
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens

        _base_url = base_url or os.getenv("LLM_ROUTER_BASE_URL", "http://localhost:8000/v1")
        _api_key = api_key or os.getenv("LLM_ROUTER_API_KEY", "no-key")

        self._client = AsyncOpenAI(
            base_url=_base_url,
            api_key=_api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    # ── read-only properties ─────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    # ── abstract / public API ────────────────────────────────────────────

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        user: str | None = None,
        metadata: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Asynchronous, non-streaming chat completion using Responses API."""
        ...

    @abstractmethod
    async def chat_streamly(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        user: str | None = None,
        metadata: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Asynchronous streaming — yields content delta strings."""
        ...

    # ── helper ───────────────────────────────────────────────────────────

    def _build_params(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        user: str | None = None,
        metadata: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Build the kwargs dict for ``client.responses.create()``.

        ``None`` values are omitted so the router uses its own defaults.
        """
        params: dict[str, Any] = {
            "model": self._model_name,
            "input": messages,  # Responses API uses 'input' instead of 'messages'
            "stream": stream,
            "temperature": temperature if temperature is not None else self._default_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self._default_max_tokens,
        }

        # Handle Structured Outputs parameter shift: `response_format` -> `text.format`
        if response_format is not None:
            params["text"] = {"format": response_format}

        # Optional fields — only send when explicitly provided.
        _optional: dict[str, Any] = {
            "top_p": top_p,
            "stop": stop,
            "tools": tools,
            "tool_choice": tool_choice,
            "user": user,
            "metadata": metadata,
            "extra_body": extra_body,
        }
        for key, value in _optional.items():
            if value is not None:
                params[key] = value

        return params

    def _parse_response(self, response: Any) -> LLMResult:
        """Convert an OpenAI Response object into LLMResult."""
        # Responses SDK gives us `response.output_text` as a helper
        content = getattr(response, "output_text", "")

        # Verify Fallback for content
        if (
            not content
            and hasattr(response, "output")
            and isinstance(response.output, list)
            and len(response.output) > 0
        ):
            first_item = response.output[0]
            if hasattr(first_item, "text"):
                content = first_item.text
            elif hasattr(first_item, "content"):
                content = first_item.content

        usage = getattr(response, "usage", None)

        return LLMResult(
            content=content,
            total_tokens=usage.total_tokens if usage else 0,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=None,  # finish_reason format varies with Responses, skip for now.
            raw=response.model_dump() if hasattr(response, "model_dump") else {},
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} model={self._model_name!r}>"


# ──────────────────────────────────────────────────────────────────────────────
# Concrete Strategies
# ──────────────────────────────────────────────────────────────────────────────


class OpenAIChat(Base):
    """
    Default strategy — works for any provider whose model string follows
    ``provider/model`` and the router handles everything transparently via
    the new Responses API.
    """

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        user: str | None = None,
        metadata: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        params = self._build_params(
            messages,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            user=user,
            metadata=metadata,
            extra_body=extra_body,
        )
        logger.debug("chat request  → %s | params=%s", self._model_name, params)

        # Shifted to Responses API: client.responses.create
        response = await self._client.responses.create(**params)

        result = self._parse_response(response)
        logger.debug(
            "chat response ← %s | tokens=%d (prompt=%d, completion=%d)",
            self._model_name,
            result.total_tokens,
            result.prompt_tokens,
            result.completion_tokens,
        )
        return result

    async def chat_streamly(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        user: str | None = None,
        metadata: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str]:
        params = self._build_params(
            messages,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            user=user,
            metadata=metadata,
            extra_body=extra_body,
        )
        logger.debug("chat_streamly → %s", self._model_name)

        # Shifted to Responses API: client.responses.create
        stream = await self._client.responses.create(**params)

        async for chunk in stream:
            # Check different attributes for where the streamed text is located
            if hasattr(chunk, "delta") and hasattr(chunk.delta, "text") and chunk.delta.text:
                yield chunk.delta.text
            elif hasattr(chunk, "output_text") and chunk.output_text:
                yield chunk.output_text
            elif (
                hasattr(chunk, "choices")
                and chunk.choices
                and hasattr(chunk.choices[0], "delta")
                and hasattr(chunk.choices[0].delta, "content")
                and chunk.choices[0].delta.content
            ):
                # Fallback purely in case of backwards stream format compatibility
                yield chunk.choices[0].delta.content


class GeminiChat(OpenAIChat):
    """
    Strategy for ``gemini/*`` models.
    """

    pass


class OllamaChat(OpenAIChat):
    """
    Strategy for ``ollama/*`` models.
    """

    pass


class VLLMChat(OpenAIChat):
    """
    Strategy for ``vllm/*`` models.
    """

    pass


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────


class ChatModelFactory:
    """
    Factory that maps a **provider prefix** to a concrete ``Base`` strategy.

    Usage::

        model = ChatModelFactory.create("gpt-5.4-nano")
        result = await model.chat([{"role": "user", "content": "Hello!"}])

        # streaming
        async for token in model.chat_streamly([{"role": "user", "content": "Hi"}]):
            print(token, end="", flush=True)
    """

    _REGISTRY: dict[str, type[Base]] = {
        "openai": OpenAIChat,
        "gemini": GeminiChat,
        "ollama": OllamaChat,
        "vllm": VLLMChat,
    }

    @classmethod
    def register(cls, provider: str, strategy_cls: type[Base]) -> None:
        if not issubclass(strategy_cls, Base):
            raise TypeError(f"{strategy_cls!r} must be a subclass of Base")
        cls._REGISTRY[provider.lower()] = strategy_cls
        logger.info("Registered LLM strategy %s → %s", provider, strategy_cls.__name__)

    @classmethod
    def create(
        cls,
        model_name: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        default_temperature: float = 0.7,
        default_max_tokens: int = 4096,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> Base:
        if "/" not in model_name:
            raise ValueError(
                f"model_name must follow 'provider/model' format, got: {model_name!r}. "
                f"Examples: 'gpt-5.4-nano', 'gemini/gemini-2.5-flash'"
            )

        provider = model_name.split("/", 1)[0].lower()
        strategy_cls = cls._REGISTRY.get(provider, OpenAIChat)

        logger.debug(
            "Factory → provider=%s, strategy=%s, model=%s",
            provider,
            strategy_cls.__name__,
            model_name,
        )

        return strategy_cls(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )

    @classmethod
    def list_providers(cls) -> list[str]:
        return sorted(cls._REGISTRY.keys())
