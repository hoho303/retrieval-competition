import json
from typing import Any

from datastore.models import DocumentPayloadFilter, Query
from services.retrieve.preprocess import Preprocess, EmbeddingPreprocess
from schemas import LawDocumentPayloadFilter
from services.llm.base import LLMTool, LLMToolParam
from loguru import logger

class QueryBase:
    def _preprocess_query(self, query: str) -> str:
        return Preprocess().preprocess_query(query)

    def query(self, query: str | None = None, top_k: int = 5, filter: DocumentPayloadFilter | None = None) -> Query:
        preprocessed_query = self._preprocess_query(query) if query is not None else None
        return Query(query=preprocessed_query, top_k=top_k, filter=filter)

class LegalQuery(QueryBase):
    def __init__(self):
        self.llm_tool = LLMTool(
            name="rewrite_query",
            param=LLMToolParam(
                model_config={
                    "model_name": "gpt-5.4-mini",
                    "provider": "openai",
                    "default_temperature": 0,
                },
                tool_prompt_config={
                    "system_prompt": "system_rewrite_query",
                    "user_prompt": "user_rewrite_query",
                }
            )
        )

    def _preprocess_query(self, query: str) -> str:
        return EmbeddingPreprocess().preprocess_query(query)

    def _parse_rewritten_queries(self, content: str, fallback_query: str) -> list[str]:
        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`").strip()
            if content.startswith("json"):
                content = content[4:].strip()

        try:
            rewritten_queries = json.loads(content)
        except json.JSONDecodeError as error:
            logger.warning(f"Failed to parse rewritten queries: {error}")
            return [fallback_query]

        if not isinstance(rewritten_queries, list):
            logger.warning(f"Rewritten queries must be a list: {rewritten_queries}")
            return [fallback_query]

        rewritten_queries = [
            query.strip()
            for query in rewritten_queries
            if isinstance(query, str) and query.strip()
        ]
        return rewritten_queries or [fallback_query]

    async def compile(
        self, 
        query: str | None = None, 
        top_k: int = 5, 
        filter: LawDocumentPayloadFilter | None = None, 
        **kwargs: Any
    ) -> list[Query]:

        # filter = self._make_filter(**kwargs)
        preprocessed_query = self._preprocess_query(query) if query is not None else None
        
        logger.info(f"Preprocessed query: {preprocessed_query}")
        response = await self.llm_tool.invoke_async(user_input=preprocessed_query) if preprocessed_query is not None else None
        rewritten_queries = self._parse_rewritten_queries(response.content, preprocessed_query) if response is not None else []
        logger.info(f"Rewritten queries: {rewritten_queries}")

        return [Query(query=query, top_k=top_k, filter=filter) for query in rewritten_queries]

    async def compile_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        filter: LawDocumentPayloadFilter | None = None,
        **kwargs: Any
    ) -> list[list[Query]]:
        preprocessed_queries = [self._preprocess_query(query) for query in queries]
        batch_responses = await self.llm_tool.batch_async(
            [{"user_input": query} for query in preprocessed_queries]
        )
        rewritten_queries = []
        for preprocessed_query, response in zip(preprocessed_queries, batch_responses, strict=False):
            if isinstance(response, BaseException):
                logger.warning(f"Failed to rewrite query='{preprocessed_query}': {response}")
                rewritten_queries.append([preprocessed_query])
                continue

            rewritten_queries.append(self._parse_rewritten_queries(response.content, preprocessed_query))
        
        # # No rewrite
        # rewritten_queries = [[query] for query in preprocessed_queries]

        return [
            [Query(query=query, top_k=top_k, filter=filter) for query in query_group]
            for query_group in rewritten_queries
        ]

    def _make_filter(
        self,
        **kwargs: Any
    ) -> LawDocumentPayloadFilter:
        return LawDocumentPayloadFilter(**kwargs)
