import asyncio
from typing import Any

from services.model_client import BgeM3RerankerModelClient

class BgeM3Reranker:
    def __init__(self, model_client: BgeM3RerankerModelClient):
        self.model_client = model_client

    def _prepare_payload(self, query: str, documents: list[str]) -> dict[str, Any]:
        payload = {
            "inputs": [
                {
                    "name": "QUERY",
                    "shape": [1],
                    "datatype": "BYTES",
                    "data": [query],
                },
                {
                    "name": "TEXTS",
                    "shape": [len(documents)],
                    "datatype": "BYTES",
                    "data": documents,
                }
            ]
        }
        return payload

    def _convert_response(self, response: dict[str, Any]) -> tuple[list[Any], list[Any]]:
        outputs = {output["name"]: output["data"] for output in response["outputs"]}
        indices = outputs["indices"]
        scores = outputs["normalized_scores"]
        return indices, scores

    async def rerank(self, query: str, documents: list[str]) -> dict[str, Any]:
        payload = self._prepare_payload(query, documents)
        response = await self.model_client.rerank_async(payload)
        indices, scores = self._convert_response(response)
        results = {
            "indices": indices,
            "scores": scores,
        }
        return results

    async def rerank_batch(
        self,
        queries: list[str],
        documents_by_query: list[list[str]],
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        payloads = [
            self._prepare_payload(query, documents)
            for query, documents in zip(queries, documents_by_query, strict=True)
        ]

        responses = []
        for start_index in range(0, len(payloads), batch_size):
            batch_payloads = payloads[start_index:start_index + batch_size]
            batch_responses = await asyncio.gather(
                *(self.model_client.rerank_async(payload) for payload in batch_payloads)
            )
            responses.extend(batch_responses)

        results = []
        for response in responses:
            indices, scores = self._convert_response(response)
            results.append({
                "indices": indices,
                "scores": scores,
            })
        return results
