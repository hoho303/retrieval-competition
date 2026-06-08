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

    def _get_document_code(self, doc) -> str | None:
        payload = doc.payload
        metadata = payload.metadata if payload is not None else None
        legal_ground = metadata.legal_ground if metadata is not None else None
        if legal_ground is not None and legal_ground.code is not None:
            return str(legal_ground.code)
        if payload is not None and payload.id is not None:
            return str(payload.id)
        if doc.id is not None:
            return str(doc.id)
        return None

    def _format_documents(
        self,
        query_result: QueryResult,
        vote_counts: dict[str, int] | None = None,
        source_query_count: int | None = None,
    ) -> str:
        formatted_documents = []
        for index, doc in enumerate(query_result.results, start=1):
            payload = doc.payload
            metadata = payload.metadata if payload is not None else None
            legal_ground = metadata.legal_ground if metadata is not None else None
            code = self._get_document_code(doc)
            text = payload.text if payload is not None and payload.text is not None else ""
            if not text and legal_ground is not None:
                text = legal_ground.text or ""

            document_lines = [
                f"[{index}]",
                f"code: {code}",
                f"score: {doc.score}",
            ]
            if vote_counts is not None:
                vote_count = vote_counts.get(code, 0) if code is not None else 0
                document_lines.append(f"vote_count: {vote_count}")
                if source_query_count is not None:
                    document_lines.append(f"source_query_count: {source_query_count}")
            document_lines.append(f"text: {text}")
            formatted_documents.append("\n".join(document_lines))

        return "\n\n".join(formatted_documents)

    def _parse_ranking(self, content: str, result_count: int) -> list[int]:
        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`").strip()
            if content.startswith("json"):
                content = content[4:].strip()

        ranking = json.loads(content)
        if isinstance(ranking, dict):
            ranking = ranking.get("ranking")
            if ranking is None:
                raise ValueError("Rerank response must include a ranking list")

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

        if ranking and not indices:
            raise ValueError("Rerank response did not contain valid indices")

        return indices

    async def rerank(
        self,
        query_result: QueryResult,
        user_input: str | None = None,
        vote_counts: dict[str, int] | None = None,
        source_query_count: int | None = None,
        max_results: int | None = None,
    ) -> QueryResult:
        if not query_result.results:
            return query_result

        response = await self.llm_tool.invoke_async(
            user_input=user_input or query_result.query,
            query=query_result.query,
            documents=self._format_documents(query_result, vote_counts, source_query_count),
            max_results=max_results,
        )
        try:
            indices = self._parse_ranking(response.content, len(query_result.results))
        except (json.JSONDecodeError, ValueError) as error:
            logger.warning(f"Failed to parse rerank response for query='{query_result.query}': {error}")
            return query_result

        if max_results is not None:
            indices = indices[:max_results]
        query_result.results = [query_result.results[index] for index in indices]
        return query_result

    async def rerank_batch(
        self,
        query_results: list[QueryResult],
        user_inputs: list[str] | None = None,
        vote_counts_by_query: list[dict[str, int] | None] | None = None,
        source_query_counts: list[int | None] | None = None,
        max_results_by_query: list[int | None] | None = None,
    ) -> list[QueryResult]:
        user_inputs = user_inputs or [query_result.query for query_result in query_results]
        vote_counts_by_query = vote_counts_by_query or [None] * len(query_results)
        source_query_counts = source_query_counts or [None] * len(query_results)
        max_results_by_query = max_results_by_query or [None] * len(query_results)
        batch_kwargs = [
            {
                "user_input": user_input,
                "query": query_result.query,
                "documents": self._format_documents(query_result, vote_counts, source_query_count),
                "max_results": max_results,
            }
            for user_input, query_result, vote_counts, source_query_count, max_results in zip(
                user_inputs,
                query_results,
                vote_counts_by_query,
                source_query_counts,
                max_results_by_query,
                strict=False,
            )
        ]
        responses = await self.llm_tool.batch_async(batch_kwargs)

        for query_result, response, max_results in zip(query_results, responses, max_results_by_query, strict=False):
            if isinstance(response, BaseException):
                logger.warning(f"Failed to rerank query='{query_result.query}': {response}")
                continue

            try:
                indices = self._parse_ranking(response.content, len(query_result.results))
            except (json.JSONDecodeError, ValueError) as error:
                logger.warning(f"Failed to parse rerank response for query='{query_result.query}': {error}")
                continue

            if max_results is not None:
                indices = indices[:max_results]
            query_result.results = [query_result.results[index] for index in indices]

        return query_results
