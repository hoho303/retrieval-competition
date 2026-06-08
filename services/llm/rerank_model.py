import json

from datastore.models import QueryResult
from loguru import logger

from services.llm.base import LLMTool, LLMToolParam


class LLMReranker:
    def __init__(self):
        self.llm_tool = LLMTool(
            name="rerank_legal_docs",
            param=LLMToolParam(
                model_config={
                    "model_name": "gpt-5.4-mini",
                    "provider": "openai",
                    "default_temperature": 1,
                    "default_reasoning_effort": "medium",
                },
                tool_prompt_config={
                    "system_prompt": "system_rerank_legal_docs",
                    "user_prompt": "user_rerank_legal_docs",
                }
            )
        )

    def _format_documents(self, query_result: QueryResult) -> str:
        formatted_documents = []
        for index, doc in enumerate(query_result.results, start=1):
            payload = doc.payload
            metadata = payload.metadata if payload is not None else None
            legal_ground = metadata.legal_ground if metadata is not None else None
            code = legal_ground.code if legal_ground is not None and legal_ground.code is not None else doc.id
            text = payload.text if payload is not None and payload.text is not None else ""
            if not text and legal_ground is not None:
                text = legal_ground.text or ""

            formatted_documents.append(
                f"[{index}]\n"
                f"code: {code}\n"
                f"score: {doc.score}\n"
                f"text: {text}"
            )

        return "\n\n".join(formatted_documents)

    def _parse_ranking(self, content: str, result_count: int) -> list[int]:
        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`").strip()
            if content.startswith("json"):
                content = content[4:].strip()

        ranking = json.loads(content)
        if isinstance(ranking, dict):
            ranking = ranking.get("ranking", [])

        if not isinstance(ranking, list):
            raise ValueError("Rerank response must be a list of indices")

        indices = []
        seen = set()
        for item in ranking:
            try:
                index = int(item) - 1
            except (TypeError, ValueError):
                continue

            if 0 <= index < result_count and index not in seen:
                indices.append(index)
                seen.add(index)

        indices.extend(index for index in range(result_count) if index not in seen)
        return indices

    async def rerank(self, query_result: QueryResult, user_input: str | None = None) -> QueryResult:
        if not query_result.results:
            return query_result

        response = await self.llm_tool.invoke_async(
            user_input=user_input or query_result.query,
            query=query_result.query,
            documents=self._format_documents(query_result),
        )
        try:
            indices = self._parse_ranking(response.content, len(query_result.results))
        except (json.JSONDecodeError, ValueError) as error:
            logger.warning(f"Failed to parse rerank response for query='{query_result.query}': {error}")
            return query_result

        query_result.results = [query_result.results[index] for index in indices]
        return query_result

    async def rerank_batch(
        self,
        query_results: list[QueryResult],
        user_inputs: list[str] | None = None
    ) -> list[QueryResult]:
        user_inputs = user_inputs or [query_result.query for query_result in query_results]
        batch_kwargs = [
            {
                "user_input": user_input,
                "query": query_result.query,
                "documents": self._format_documents(query_result),
            }
            for user_input, query_result in zip(user_inputs, query_results, strict=False)
        ]
        responses = await self.llm_tool.batch_async(batch_kwargs)

        for query_result, response in zip(query_results, responses, strict=False):
            if isinstance(response, BaseException):
                logger.warning(f"Failed to rerank query='{query_result.query}': {response}")
                continue

            try:
                indices = self._parse_ranking(response.content, len(query_result.results))
            except (json.JSONDecodeError, ValueError) as error:
                logger.warning(f"Failed to parse rerank response for query='{query_result.query}': {error}")
                continue

            query_result.results = [query_result.results[index] for index in indices]

        return query_results
