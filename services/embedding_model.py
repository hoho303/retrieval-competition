# import joblib
import json
from typing import Any

import numpy as np
from services.model_client import BgeM3ModelClient, ModelClient

# print("models.py được load")
# print(globals())

DEVICE = "cpu"


class EmbeddingModel:
    def __init__(self, path: str, model_client: Any) -> None:
        self.model_client = model_client

    # def _pre_process(self, text: List[str], type_text: int) -> List[str]:
    #     # logger.debug("Pre-processing embedding text.")
    #     """
    #     Preprocess the text before embedding.
    #     Args:
    #         text: The text to preprocess.
    #         type_text: The type of text to preprocess.
    #                 1: text for model style Question - Question
    #                 2: text for model style Quesiton - Answer
    #                 3: text for model style Question - Docs TVPL
    #                 4: text for model style Sentence - Web
    #     Returns:
    #         The preprocessed text.
    #     """

    #     result = EmbeddingPreprocess().template_method(text)
    #     return result

    def _post_process(self, prediction: Any) -> list[list[str]]:
        pass

    def _prepare_payload(self, text: list[str]) -> dict[str, Any]:
        payload = {
            "inputs": [
                {
                    "name": "TEXT",
                    "shape": [len(text)],
                    "datatype": "BYTES",
                    "data": text,
                }
            ]
        }
        return payload

    def _embedding(self, text: Any, batch_size: int) -> list[list[float]]:
        prediction_result_client = self.model_client.encode(text)
        embedding_shape = prediction_result_client["outputs"][0]["shape"]
        embedding = np.array(prediction_result_client["outputs"][0]["data"]).reshape(embedding_shape[0], -1)
        prediction_result_1 = [[np.float32(x) for x in sublist] for sublist in embedding]
        return prediction_result_1

    def embedding(self, text: list[str], batch_size: int) -> list[list[float]]:
        payload = self._prepare_payload(text)
        embedding_texts = self._embedding(payload, batch_size)

        return embedding_texts

    async def _embedding_async(self, text: list[str], batch_size: int) -> list[list[float]]:
        pass

    async def embedding_async(self, text: list[str], batch_size: int) -> list[list[float]]:
        payload = self._prepare_payload(text)
        embedding_texts = await self._embedding_async(payload, batch_size)
        return embedding_texts


class BgeM3Embedding(EmbeddingModel):
    def _prepare_payload(self, text: list[str]) -> dict[str, Any]:
        payload = {
            "inputs": [
                {
                    "name": "TEXT",
                    "shape": [len(text)],
                    "datatype": "BYTES",
                    "data": text,
                },
            ],
            "parameters": {
                "return_dense": True,
                "return_sparse": True,
                "return_colbert_vecs": False,
            },
        }
        return payload

    def _convert_response(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        prediction_result_client = response["outputs"][0]["data"]

        results = []
        for item in prediction_result_client:
            item = json.loads(item)
            dense = item["dense_vecs"].tolist() if hasattr(item["dense_vecs"], "tolist") else item["dense_vecs"]
            # colbert = item["colbert_vecs"].tolist() if hasattr(
            #     item["colbert_vecs"], "tolist"
            # ) else item["colbert_vecs"]

            lexical = item["lexical_weights"]
            if isinstance(lexical, dict):
                sparse_indices = lexical["indices"]
                sparse_values = lexical["values"]

            dense_converted = [float(x) for x in dense]
            # colbert_converted = [[float(x) for x in sublist] for sublist in colbert]
            sparse_indices_converted = [int(idx) for idx in sparse_indices]
            sparse_values_converted = [float(val) for val in sparse_values]

            results.append(
                {
                    "dense": dense_converted,
                    "sparse": {
                        "indices": sparse_indices_converted,
                        "values": sparse_values_converted,
                    },
                    # "colbert": colbert_converted
                }
            )
        return results

    def _embedding(self, payload: dict[str, Any], batch_size: int) -> list[dict[str, Any]]:
        # BGE_M3 prediction returns a list of dictionaries as specified
        prediction_result_client = self.model_client.encode(payload)
        results = self._convert_response(prediction_result_client)

        return results

    async def _embedding_async(self, payload: dict[str, Any], batch_size: int) -> list[dict[str, Any]]:
        prediction_result_client = await self.model_client.encode_async(payload)
        results = self._convert_response(prediction_result_client)
        return results


vbe_model = EmbeddingModel(path="", model_client=ModelClient.get_instance())
bge_m3_model = BgeM3Embedding(path="", model_client=BgeM3ModelClient.get_instance())
