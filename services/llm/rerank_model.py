import asyncio
import json

import tiktoken
from datastore.models import QueryResult
from loguru import logger
from pydantic import BaseModel, ConfigDict

from services.llm.base import LLMTool, LLMToolParam
from config.environment import ENV
from dotenv import load_dotenv

load_dotenv()

class RerankResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ranking: list[int]


class LLMReranker:
    def __init__(
        self,
        retry_count: int = 2,
        retry_delay: float = 1.0,
        max_token: int | None = None,
    ):
        self.retry_count = max(0, int(retry_count))
        self.retry_delay = max(0.0, float(retry_delay))
        self.max_token = int(max_token) if max_token is not None else None
        if self.max_token is not None and self.max_token <= 0:
            raise ValueError("max_token must be greater than 0")
        model_config = {
            "model_name": ENV.llm_model_name or "gpt-5.4-mini",
            "provider": "openai",
            # "default_temperature": 1,
            # "default_reasoning_effort": "low",
            # "default_max_tokens": 1024,
        }
        try:
            self.tokenizer = tiktoken.encoding_for_model(model_config["model_name"])
        except KeyError:
            self.tokenizer = tiktoken.get_encoding("o200k_base")
        self.llm_tool = LLMTool(
            name="rerank_legal_docs",
            param=LLMToolParam(
                model_config=model_config,
                tool_prompt_config={
                    "system_prompt": "system_rerank_legal_docs",
                    "user_prompt": "user_rerank_legal_docs",
                },
                response_schema=RerankResponse,
            )
        )

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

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

    def _limit_query_result_by_max_token(
        self,
        query_result: QueryResult,
        vote_counts: dict[str, int] | None = None,
        source_query_count: int | None = None,
    ) -> QueryResult:
        if self.max_token is None:
            return query_result

        selected_results = []
        for doc in query_result.results:
            candidate_result = QueryResult(
                query=query_result.query,
                results=[*selected_results, doc]
            )
            candidate_documents = self._format_documents(
                candidate_result,
                vote_counts,
                source_query_count,
            )
            if self._count_tokens(candidate_documents) > self.max_token:
                continue
            selected_results.append(doc)

        # if len(selected_results) < len(query_result.results):
        #     logger.debug(
        #         f"Limited rerank candidates for query='{query_result.query}' "
        #         f"from {len(query_result.results)} to {len(selected_results)} "
        #         f"with max_token={self.max_token}"
        #     )

        return QueryResult(query=query_result.query, results=selected_results)

    def _parse_ranking(self, content: str, result_count: int) -> list[int]:
        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`").strip()
            if content.startswith("json"):
                content = content[4:].strip()

        ranking = json.loads(content)
        if isinstance(ranking, dict):
            ranking = RerankResponse.model_validate(ranking).ranking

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

        rerank_query_result = self._limit_query_result_by_max_token(
            query_result,
            vote_counts,
            source_query_count,
        )
        if not rerank_query_result.results:
            return query_result

        rerank_kwargs = {
            "user_input": user_input or rerank_query_result.query,
            "query": rerank_query_result.query,
            "documents": self._format_documents(
                rerank_query_result,
                vote_counts,
                source_query_count,
            ),
            "max_results": max_results,
        }
        total_attempts = self.retry_count + 1
        indices: list[int] | None = None
        for attempt in range(1, total_attempts + 1):
            response = await self.llm_tool.invoke_async(**rerank_kwargs)
            try:
                indices = self._parse_ranking(
                    response.content,
                    len(rerank_query_result.results),
                )
                break
            except (json.JSONDecodeError, ValueError) as error:
                if attempt >= total_attempts:
                    logger.warning(
                        f"Failed to parse rerank response for query='{query_result.query}' "
                        f"after {total_attempts} attempts: {error}"
                    )
                    return query_result

                logger.warning(
                    f"Failed to parse rerank response for query='{query_result.query}' "
                    f"on attempt {attempt}/{total_attempts}: {error}. "
                    f"Retrying in {self.retry_delay}s..."
                )
                await asyncio.sleep(self.retry_delay)

        if max_results is not None:
            indices = indices[:max_results]
        query_result.results = [rerank_query_result.results[index] for index in indices]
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
        rerank_query_results = [
            self._limit_query_result_by_max_token(
                query_result,
                vote_counts,
                source_query_count,
            )
            for query_result, vote_counts, source_query_count in zip(
                query_results,
                vote_counts_by_query,
                source_query_counts,
                strict=False,
            )
        ]
        batch_kwargs = [
            {
                "user_input": user_input,
                "query": rerank_query_result.query,
                "documents": self._format_documents(
                    rerank_query_result,
                    vote_counts,
                    source_query_count,
                ),
                "max_results": max_results,
            }
            for user_input, rerank_query_result, vote_counts, source_query_count, max_results in zip(
                user_inputs,
                rerank_query_results,
                vote_counts_by_query,
                source_query_counts,
                max_results_by_query,
                strict=False,
            )
        ]

        pending_indices = [
            index
            for index, rerank_query_result in enumerate(rerank_query_results)
            if rerank_query_result.results
        ]
        if not pending_indices:
            return query_results

        ranking_by_index: dict[int, list[int]] = {}
        total_attempts = self.retry_count + 1

        for attempt in range(1, total_attempts + 1):
            responses = await self.llm_tool.batch_async(
                [batch_kwargs[index] for index in pending_indices]
            )
            next_pending_indices = []

            for index, response in zip(pending_indices, responses, strict=False):
                query_result = rerank_query_results[index]
                if isinstance(response, BaseException):
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to rerank query='{query_result.query}' "
                            f"after {total_attempts} attempts: {response}"
                        )
                        continue

                    logger.warning(
                        f"Failed to rerank query='{query_result.query}' "
                        f"on attempt {attempt}/{total_attempts}: {response}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    next_pending_indices.append(index)
                    continue

                try:
                    ranking_by_index[index] = self._parse_ranking(
                        response.content,
                        len(rerank_query_results[index].results),
                    )
                except (json.JSONDecodeError, ValueError) as error:
                    if attempt >= total_attempts:
                        logger.warning(
                            f"Failed to parse rerank response for query='{query_result.query}' "
                            f"after {total_attempts} attempts: {error}"
                        )
                        continue

                    logger.warning(
                        f"Failed to parse rerank response for query='{query_result.query}' "
                        f"on attempt {attempt}/{total_attempts}: {error}. "
                        f"Retrying in {self.retry_delay}s..."
                    )
                    next_pending_indices.append(index)

            if not next_pending_indices:
                break

            pending_indices = next_pending_indices
            await asyncio.sleep(self.retry_delay)

        for query_index, indices in ranking_by_index.items():
            query_result = query_results[query_index]
            rerank_query_result = rerank_query_results[query_index]
            max_results = max_results_by_query[query_index]
            if max_results is not None:
                indices = indices[:max_results]
            query_result.results = [
                rerank_query_result.results[ranking_index]
                for ranking_index in indices
            ]

        return query_results
