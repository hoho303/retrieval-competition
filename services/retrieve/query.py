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
                    "model_name": "gpt-5.4-nano",
                    "provider": "openai",
                    "default_temperature": 0
                },
                tool_prompt_config={
                    "system_prompt": "system_rewrite_query",
                    "user_prompt": "user_rewrite_query",
                }
            )
        )

    def _preprocess_query(self, query: str) -> str:
        return EmbeddingPreprocess().preprocess_query(query)

    async def compile(
        self, 
        query: str | None = None, 
        top_k: int = 5, 
        filter: LawDocumentPayloadFilter | None = None, 
        **kwargs: Any) -> Query:

        # filter = self._make_filter(**kwargs)
        preprocessed_query = self._preprocess_query(query) if query is not None else None
        
        logger.info(f"Preprocessed query: {preprocessed_query}")
        rewritten_query = await self.llm_tool.invoke_async(user_input=preprocessed_query) if preprocessed_query is not None else None
        logger.info(f"Rewritten query: {rewritten_query}")

        return Query(query=rewritten_query, top_k=top_k, filter=filter)

    async def compile_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        filter: LawDocumentPayloadFilter | None = None,
        **kwargs: Any
    ) -> list[Query]:
        preprocessed_queries = [self._preprocess_query(query) for query in queries]
        batch_responses = await self.llm_tool.batch_async(
            [{"user_input": query} for query in preprocessed_queries]
        )
        rewritten_queries = [response.content for response in batch_responses]
        return [Query(query=query, top_k=top_k, filter=filter) for query in rewritten_queries]

    def _make_filter(
        self,
        **kwargs: Any
    ) -> LawDocumentPayloadFilter:
        return LawDocumentPayloadFilter(**kwargs)