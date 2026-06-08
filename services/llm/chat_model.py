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
    │    • chat()           — asynchronous completion         │
    │    • chat_streamly()  — asynchronous streaming          │
    ├─────────────────────────────────────────────────────────┤
    │  OpenAIStyleChat      (Strategy — default)              │
    │  GeminiChat           (Strategy — gemini)               │
    │  OllamaChat           (Strategy — ollama)               │
    │  VLLMChat             (Strategy — vllm)                 │
    └─────────────────────────────────────────────────────────┘

All providers talk to the **same** Router API Service whose endpoint is
``POST /v1/chat/completions`` and expects models in ``provider/model`` format.
The OpenAI Python client is reused because the router is OpenAI-compatible.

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

from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

load_dotenv()

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Value Objects
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LLMResult:
    """Immutable wrapper around a chat-completion response."""

    content: str
    """The assistant's reply text (first choice)."""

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
    Strategy interface for every LLM provider.

    Subclasses only need to override ``chat`` and ``chat_streamly`` if they want
    provider-specific pre-/post-processing.  The default implementations already
    work for any OpenAI-compatible router.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        default_temperature: float = 0.7,
        default_max_tokens: int = 4096,
        default_reasoning_effort: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self._model_name = model_name
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._default_reasoning_effort = default_reasoning_effort

        _base_url = base_url or os.getenv("LITELLM_BASE_URL", "http://localhost:8000/v1")
        _api_key = api_key or os.getenv("LITELLM_API_KEY", "no-key")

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
        reasoning_effort: str | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Asynchronous, non-streaming chat completion."""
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
        reasoning_effort: str | None = None,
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
        reasoning_effort: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """
        Build the kwargs dict for ``client.chat.completions.create()``.

        ``None`` values are omitted so the router uses its own defaults.
        """
        params: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "stream": stream,
            "temperature": temperature if temperature is not None else self._default_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self._default_max_tokens,
        }

        # Optional fields — only send when explicitly provided.
        _optional: dict[str, Any] = {
            "top_p": top_p,
            "stop": stop,
            "tools": tools,
            "tool_choice": tool_choice,
            "response_format": response_format,
            "user": user,
            "metadata": metadata,
            "extra_body": extra_body,
            "reasoning_effort": (
                reasoning_effort
                if reasoning_effort is not None
                else self._default_reasoning_effort
            ),
            "seed": seed,
        }
        for key, value in _optional.items():
            if value is not None:
                params[key] = value

        return params

    def _parse_completion(self, completion: ChatCompletion) -> LLMResult:
        """Convert an OpenAI ``ChatCompletion`` object into ``LLMResult``."""
        choice = completion.choices[0]
        usage = completion.usage

        return LLMResult(
            content=choice.message.content or "",
            total_tokens=usage.total_tokens if usage else 0,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
            raw=completion.model_dump(),
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} model={self._model_name!r}>"


# ──────────────────────────────────────────────────────────────────────────────
# Concrete Strategies
# ──────────────────────────────────────────────────────────────────────────────


class OpenAIChat(Base):
    """
    Default strategy — works for any provider whose model string follows
    ``provider/model`` and the router handles everything transparently.

    Covers: ``gpt-5.4-nano``, and any future OpenAI-compatible provider.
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
        reasoning_effort: str | None = None,
        seed: int | None = None,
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
            reasoning_effort=reasoning_effort,
            seed=seed,
        )
        logger.debug("chat request  → %s | params=%s", self._model_name, params)

        completion: ChatCompletion = await self._client.chat.completions.create(**params)

        result = self._parse_completion(completion)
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
        reasoning_effort: str | None = None,
        seed: int | None = None,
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
            reasoning_effort=reasoning_effort,
            seed=seed,
        )
        logger.debug("chat_streamly → %s", self._model_name)

        stream = await self._client.chat.completions.create(**params)

        async for chunk in stream:
            chunk: ChatCompletionChunk
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class GeminiChat(OpenAIChat):
    """
    Strategy for ``gemini/*`` models.

    The Router API already normalizes Gemini into OpenAI format, so this class
    inherits everything from ``OpenAIStyleChat``.  Override hooks are provided
    in case Gemini-specific pre-/post-processing is needed in the future.
    """

    pass


class OllamaChat(OpenAIChat):
    """
    Strategy for ``ollama/*`` models.

    Same as the default — the router transparently proxies Ollama behind an
    OpenAI-compatible interface.  Exists as a named slot for future overrides
    (e.g. custom ``keep_alive`` via ``extra_body``).
    """

    pass


class VLLMChat(OpenAIChat):
    """
    Strategy for ``vllm/*`` models.

    Identical to the default today.  Can be extended for vLLM-specific knobs
    such as ``best_of``, ``use_beam_search``, etc. via ``extra_body``.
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

    # registry: provider-prefix → strategy class
    _REGISTRY: dict[str, type[Base]] = {
        "openai": OpenAIChat,
        "gemini": GeminiChat,
        "ollama": OllamaChat,
        "vllm": VLLMChat,
    }

    @classmethod
    def register(cls, provider: str, strategy_cls: type[Base]) -> None:
        """
        Register (or override) a strategy class for a provider prefix.

        Args:
            provider: Lower-case provider name (e.g. ``"anthropic"``).
            strategy_cls: A subclass of ``Base``.
        """
        if not issubclass(strategy_cls, Base):
            raise TypeError(f"{strategy_cls!r} must be a subclass of Base")
        cls._REGISTRY[provider.lower()] = strategy_cls
        logger.info("Registered LLM strategy %s → %s", provider, strategy_cls.__name__)

    @classmethod
    def create(
        cls,
        provider: str,
        model_name: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        default_temperature: float = 0.7,
        default_max_tokens: int = 4096,
        default_reasoning_effort: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> Base:
        """
        Create a chat-model strategy from a ``provider/model`` string.

        The *provider* portion is extracted from ``model_name`` by splitting on
        the first ``/``.  If no registered provider is found, the default
        ``OpenAIStyleChat`` strategy is used — which works for any
        OpenAI-compatible model.

        Args:
            model_name: Full model identifier in ``provider/model`` format.
            base_url: Override the router base URL (default: env ``LLM_ROUTER_BASE_URL``).
            api_key: Override the router API key (default: env ``LLM_ROUTER_API_KEY``).
            default_temperature: Fallback temperature when not specified per-call.
            default_max_tokens: Fallback max_tokens when not specified per-call.
            timeout: HTTP request timeout in seconds.
            max_retries: Number of automatic retries on transient errors.

        Returns:
            An initialised ``Base`` strategy instance.

        Raises:
            ValueError: If ``model_name`` does not contain a ``/``.
        """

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
            default_reasoning_effort=default_reasoning_effort,
            timeout=timeout,
            max_retries=max_retries,
        )

    @classmethod
    def list_providers(cls) -> list[str]:
        """Return all registered provider prefixes."""
        return sorted(cls._REGISTRY.keys())
