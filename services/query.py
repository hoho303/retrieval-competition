from typing import Any

from datastore.models import DocumentPayloadFilter, Query
from services.preprocess import Preprocess, EmbeddingPreprocess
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
                },
                tool_prompt_config={
                    "system_prompt_name": "system_rewrite_query",
                    "user_prompt_name": "user_rewrite_query",
                }
            )
        )

    def _preprocess_query(self, query: str) -> str:
        return EmbeddingPreprocess().preprocess_query(query)
    
    async def _rewrite_query(self, query: str) -> str:
        result = await self.llm_tool.invoke_async(user_input=query)
        return result.content

    async def query(
        self, 
        query: str | None = None, 
        top_k: int = 5, 
        filter: LawDocumentPayloadFilter | None = None, 
        **kwargs: Any) -> Query:

        # filter = self._make_filter(**kwargs)
        preprocessed_query = self._preprocess_query(query) if query is not None else None
        
        logger.info(f"Preprocessed query: {preprocessed_query}")
        rewritten_query = await self._rewrite_query(preprocessed_query) if preprocessed_query is not None else None
        logger.info(f"Rewritten query: {rewritten_query}")

        return Query(query=rewritten_query, top_k=top_k, filter=filter)

    def _make_filter(
        self,
        **kwargs: Any
    ) -> LawDocumentPayloadFilter:
        return LawDocumentPayloadFilter(**kwargs)