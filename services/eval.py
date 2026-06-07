import json
from pathlib import Path
from typing import Any


class LegalEvaluator:
    def __init__(self, metrics: list[str], top_k: int = 5):
        self.metrics = metrics
        self.top_k = top_k

    def load_predictions(self, predictions_path: str) -> list[dict]:
        results = []

        with open(predictions_path, encoding="utf-8") as file:
            for line in file:
                results.append(json.loads(line))

        return results

    def _score_metrics(
        self,
        precision: float,
        recall: float,
        is_full_match: bool
        ) -> dict[str, float]:
        scores = {}

        for metric in self.metrics:
            metric = metric.lower()
            if metric == "precision":
                scores[metric] = precision
            elif metric == "recall":
                scores[metric] = recall
            elif metric.startswith("f"):
                try:
                    beta = float(metric[1:] or 1)
                except ValueError as error:
                    raise ValueError(f"Unsupported metric: {metric}") from error
                if beta <= 0:
                    raise ValueError(f"Unsupported metric: {metric}")
                if not is_full_match:
                    scores[metric] = 0.0
                    continue
                beta_square = beta ** 2
                denominator = beta_square * precision + recall
                scores[metric] = (
                    (1 + beta_square) * precision * recall / denominator
                    if denominator > 0 else 0.0
                )
            else:
                raise ValueError(f"Unsupported metric: {metric}")

        return scores

    def evaluate(self, data: list[dict], results: list[Any]) -> dict:
        prediction_map = {}
        for result in results:
            query_id = result.query_id if hasattr(result, "query_id") else result.get("query_id")
            prediction_map[query_id] = result

        eval_scores = {metric.lower(): 0.0 for metric in self.metrics}
        details = []
        missing_predictions = []

        for item in data:
            query_id = item["id"]
            label = item["label"]
            prediction = prediction_map.get(query_id)

            if prediction is None:
                retrieved_doc_ids = []
                missing_predictions.append(query_id)
            elif hasattr(prediction, "retrieved_doc_ids"):
                retrieved_doc_ids = prediction.retrieved_doc_ids[:self.top_k]
            else:
                retrieved_doc_ids = prediction.get("retrieved_doc_ids", [])[:self.top_k]

            label_ids = set(label)
            retrieved_ids = set(retrieved_doc_ids)
            hit_count = len(label_ids & retrieved_ids)
            is_full_match = label_ids.issubset(retrieved_ids)
            precision = hit_count / len(retrieved_ids) if retrieved_ids else 0.0
            recall = hit_count / len(label_ids) if label_ids else 0.0
            item_scores = self._score_metrics(precision, recall, is_full_match)

            for metric, score in item_scores.items():
                eval_scores[metric] += score

            details.append({
                "query_id": query_id,
                "label": label,
                "retrieved_doc_ids": retrieved_doc_ids,
                "hit_count": hit_count,
                "is_full_match": is_full_match,
                "precision": precision,
                "recall": recall,
                **item_scores
            })

        if data:
            eval_scores = {
                metric: score / len(data)
                for metric, score in eval_scores.items()
            }

        return {
            "metrics": eval_scores,
            "num_queries": len(data),
            "top_k": self.top_k,
            "missing_predictions": missing_predictions,
            "details": details
        }

    def save_results(self, eval_results: dict, output_dir: str):
        base_dir = Path(output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        summary_path = base_dir / "eval_results.json"
        details_path = base_dir / "eval_details.jsonl"

        summary = {
            key: value
            for key, value in eval_results.items()
            if key != "details"
        }

        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

        with open(details_path, "w", encoding="utf-8") as file:
            for item in eval_results["details"]:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
