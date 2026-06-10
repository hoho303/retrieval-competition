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
                    "shape": [len(query)],
                    "datatype": "BYTES",
                    "data": query,
                },
                {
                    "name": "DOCUMENTS",
                    "shape": [len(documents)],
                    "datatype": "BYTES",
                    "data": documents,
                }
            ]
        }
        return payload

    def _convert_response(self, response: dict[str, Any]) -> list[str]:
        indices = response["outputs"][0]["data"]
        scores = response["outputs"][1]["data"]
        return indices, scores

    async def rerank(self, query: str, documents: list[str]) -> list[str]:
        payload = self._prepare_payload(query, documents)
        response = await self.model_client.rerank_async(payload)
        indices, scores = self._convert_response(response)
        results = {
            "indices": indices,
            "scores": scores,
        }
        return results
