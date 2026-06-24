import asyncio
import json
from typing import Any

from datastore.models import DocumentPayloadFilter, Query
from services.retrieve.preprocess import Preprocess, EmbeddingPreprocess
from schemas import LawDocumentPayloadFilter
from services.llm.base import LLMTool, LLMToolParam
from loguru import logger
from pydantic import BaseModel, ConfigDict
from config.environment import ENV
from dotenv import load_dotenv

load_dotenv()

class RewriteQueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[str]


class HyDEResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[str]


class QueryBase:
    def _preprocess_query(self, query: str) -> str:
        return Preprocess().preprocess_query(query)

    def query(self, query: str | None = None, top_k: int = 5, threshold: float | None = None, filter: DocumentPayloadFilter | None = None) -> Query:
        preprocessed_query = self._preprocess_query(query) if query is not None else None
        return Query(query=preprocessed_query, top_k=top_k, threshold=threshold, filter=filter)

class LegalQuery(QueryBase):
    def __init__(self, retry_count: int = 2, retry_delay: float = 1.0):
        self.retry_count = max(0, int(retry_count))
        self.retry_delay = max(0.0, float(retry_delay))
        self.llm_tool = LLMTool(
            name="rewrite_query",
            param=LLMToolParam(
                model_config={
                    "model_name": ENV.llm_model_name or "gpt-5.4-mini",
                    "provider": "openai",
                    "default_temperature": 1,
                    "default_max_tokens": 1024,
                    "default_reasoning_effort": "medium",
                },
                tool_prompt_config={
                    "system_prompt": "system_rewrite_query",
                    "user_prompt": "user_rewrite_query",
                },
                response_schema=RewriteQueryResponse,
            )
        )

    def _preprocess_query(self, query: str) -> str:
        return EmbeddingPreprocess().preprocess_query(query)

    def _parse_rewritten_queries(self, content: str) -> list[str]:
        content = content.strip()
        if not content:
            raise ValueError("LLM response content is empty")

        if content.startswith("```"):
            content = content.strip("`").strip()
            if content.startswith("json"):
                content = content[4:].strip()

        rewritten_queries = json.loads(content)
        if isinstance(rewritten_queries, dict):
            if "queries" in rewritten_queries:
                rewritten_queries = RewriteQueryResponse.model_validate(rewritten_queries).queries
            elif "documents" in rewritten_queries:
                rewritten_queries = HyDEResponse.model_validate(rewritten_queries).documents
            else:
                raise ValueError(
                    f"Rewritten queries response must include queries or documents: {rewritten_queries}"
                )

        if not isinstance(rewritten_queries, list):
            raise ValueError(f"Rewritten queries must be a list: {rewritten_queries}")

        rewritten_queries = [
            query.strip()
            for query in rewritten_queries
            if isinstance(query, str) and query.strip()
        ]
        if not rewritten_queries:
            raise ValueError("Rewritten queries must include at least one query")
        return rewritten_queries

    async def compile(
        self, 
        query: str | None = None, 
        top_k: int = 5, 
        threshold: float | None = None,
        filter: LawDocumentPayloadFilter | None = None, 
        **kwargs: Any
    ) -> list[Query]:

        # filter = self._make_filter(**kwargs)
        preprocessed_query = self._preprocess_query(query) if query is not None else None
        
        logger.info(f"Preprocessed query: {preprocessed_query}")
        if preprocessed_query is None:
            rewritten_queries = []
        else:
            rewritten_queries = [preprocessed_query]
            total_attempts = self.retry_count + 1
            for attempt in range(1, total_attempts + 1):
                response = await self.llm_tool.invoke_async(user_input=preprocessed_query)
                try:
                    rewritten_queries = self._parse_rewritten_queries(response.content)
                    break
                except (json.JSONDecodeError, ValueError) as error:
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to parse rewritten queries for query='{preprocessed_query}' "
                            f"after {total_attempts} attempts: {error}"
                        )
                        break

                    logger.warning(
                        f"Failed to parse rewritten queries for query='{preprocessed_query}' "
                        f"on attempt {attempt}/{total_attempts}: {error}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    await asyncio.sleep(self.retry_delay)
        logger.info(f"Rewritten queries: {rewritten_queries}")

        return [Query(query=query, top_k=top_k, threshold=threshold, filter=filter) for query in rewritten_queries]

    async def compile_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        threshold: float | None = None,
        filter: LawDocumentPayloadFilter | None = None,
        **kwargs: Any
    ) -> list[list[Query]]:
        preprocessed_queries = [self._preprocess_query(query) for query in queries]
        rewritten_queries = [[query] for query in preprocessed_queries]
        batch_kwargs = [{"user_input": query} for query in preprocessed_queries]
        pending_indices = list(range(len(batch_kwargs)))
        total_attempts = self.retry_count + 1

        for attempt in range(1, total_attempts + 1):
            batch_responses = await self.llm_tool.batch_async(
                [batch_kwargs[index] for index in pending_indices]
            )
            next_pending_indices = []

            for index, response in zip(pending_indices, batch_responses, strict=False):
                preprocessed_query = preprocessed_queries[index]
                if isinstance(response, BaseException):
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to rewrite query='{preprocessed_query}' "
                            f"after {total_attempts} attempts: {response}"
                        )
                        continue

                    logger.warning(
                        f"Failed to rewrite query='{preprocessed_query}' "
                        f"on attempt {attempt}/{total_attempts}: {response}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    next_pending_indices.append(index)
                    continue

                try:
                    rewritten_queries[index] = self._parse_rewritten_queries(response.content)
                except (json.JSONDecodeError, ValueError) as error:
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to parse rewritten queries for query='{preprocessed_query}' "
                            f"after {total_attempts} attempts: {error}"
                        )
                        continue

                    logger.warning(
                        f"Failed to parse rewritten queries for query='{preprocessed_query}' "
                        f"on attempt {attempt}/{total_attempts}: {error}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    next_pending_indices.append(index)

            if not next_pending_indices:
                break

            pending_indices = next_pending_indices
            await asyncio.sleep(self.retry_delay)
        
        # # No rewrite
        # rewritten_queries = [[query] for query in preprocessed_queries]

        return [
            [Query(query=query, top_k=top_k, threshold=threshold, filter=filter) for query in query_group]
            for query_group in rewritten_queries
        ]

    def _make_filter(
        self,
        **kwargs: Any
    ) -> LawDocumentPayloadFilter:
        return LawDocumentPayloadFilter(**kwargs)

class HyDEQuery(LegalQuery):
    def __init__(self, retry_count: int = 2, retry_delay: float = 1.0):
        super().__init__(retry_count, retry_delay)
        self.llm_tool = LLMTool(
            name="hyde",
            param=LLMToolParam(
                model_config={
                    "model_name": ENV.llm_model_name or "gpt-5.4-mini",
                    "provider": "openai",
                    # "default_temperature": 1,
                    # "default_max_tokens": 1024,
                    # "default_reasoning_effort": "low",
                },
                tool_prompt_config={
                    "system_prompt": "system_hyde",
                    "user_prompt": "user_hyde",
                },
                response_schema=HyDEResponse,
            )
        )

    async def compile(
        self,
        query: str | None = None,
        top_k: int = 5,
        threshold: float | None = None,
        filter: LawDocumentPayloadFilter | None = None,
        **kwargs: Any
    ) -> list[Query]:

        preprocessed_query = self._preprocess_query(query) if query is not None else None

        logger.info(f"Preprocessed query: {preprocessed_query}")
        if preprocessed_query is None:
            hypothetical_documents = []
        else:
            hypothetical_documents = [preprocessed_query]
            total_attempts = self.retry_count + 1
            for attempt in range(1, total_attempts + 1):
                response = await self.llm_tool.invoke_async(user_input=preprocessed_query)
                try:
                    hypothetical_documents = self._parse_rewritten_queries(response.content)
                    break
                except (json.JSONDecodeError, ValueError) as error:
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to parse hypothetical documents for query='{preprocessed_query}' "
                            f"after {total_attempts} attempts: {error}"
                        )
                        break

                    logger.warning(
                        f"Failed to parse hypothetical documents for query='{preprocessed_query}' "
                        f"on attempt {attempt}/{total_attempts}: {error}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    await asyncio.sleep(self.retry_delay)
        logger.info(f"Hypothetical documents: {hypothetical_documents}")

        return [Query(query=document, top_k=top_k, threshold=threshold, filter=filter) for document in hypothetical_documents]

    async def compile_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        threshold: float | None = None,
        filter: LawDocumentPayloadFilter | None = None,
        **kwargs: Any
    ) -> list[list[Query]]:
        preprocessed_queries = [self._preprocess_query(query) for query in queries]
        hypothetical_documents = [[query] for query in preprocessed_queries]
        batch_kwargs = [{"user_input": query} for query in preprocessed_queries]
        pending_indices = list(range(len(batch_kwargs)))
        total_attempts = self.retry_count + 1

        for attempt in range(1, total_attempts + 1):
            batch_responses = await self.llm_tool.batch_async(
                [batch_kwargs[index] for index in pending_indices]
            )
            next_pending_indices = []

            for index, response in zip(pending_indices, batch_responses, strict=False):
                preprocessed_query = preprocessed_queries[index]
                if isinstance(response, BaseException):
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to generate hypothetical documents for query='{preprocessed_query}' "
                            f"after {total_attempts} attempts: {response}"
                        )
                        continue

                    logger.warning(
                        f"Failed to generate hypothetical documents for query='{preprocessed_query}' "
                        f"on attempt {attempt}/{total_attempts}: {response}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    next_pending_indices.append(index)
                    continue

                try:
                    hypothetical_documents[index] = self._parse_rewritten_queries(response.content)
                except (json.JSONDecodeError, ValueError) as error:
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to parse hypothetical documents for query='{preprocessed_query}' "
                            f"after {total_attempts} attempts: {error}"
                        )
                        continue

                    logger.warning(
                        f"Failed to parse hypothetical documents for query='{preprocessed_query}' "
                        f"on attempt {attempt}/{total_attempts}: {error}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    next_pending_indices.append(index)

            if not next_pending_indices:
                break

            pending_indices = next_pending_indices
            await asyncio.sleep(self.retry_delay)

        return [
            [Query(query=document, top_k=top_k, threshold=threshold, filter=filter) for document in document_group]
            for document_group in hypothetical_documents
        ]

HydeQuery = HyDEQuery
