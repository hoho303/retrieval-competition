from dataset import Dataset
import argparse
import asyncio
from loguru import logger
from dotenv import load_dotenv
import time
from services.eval import LegalEvaluator
from services.visualize import LegalVisualizer
from config.database import POSTGRES_DB
from config.cfg import RESOURCES

load_dotenv()

def _load_resources():
    # load ids effective from file
    with open("dataset/not_effective_ids.txt", "r", encoding="utf-8") as file:
        RESOURCES["not_effective_ids"] = []
        for line in file:
            RESOURCES["not_effective_ids"].append(int(line.strip()))
    logger.info(f"Loaded {len(RESOURCES['not_effective_ids'])} not effective law ids")

    # # load ids with type id from file
    # with open("dataset/core_law_ids.txt", "r", encoding="utf-8") as file:
    #     RESOURCES["core_law_ids"] = []
    #     for line in file:
    #         RESOURCES["core_law_ids"].append(int(line.strip()))
    # logger.info(f"Loaded {len(RESOURCES['core_law_ids'])} core law ids")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="dataset/train.jsonl")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--collection_name", type=str, default="full_law_document")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max_token", type=int, default=12000)
    parser.add_argument("--num_predict", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--metrics", nargs="+", default=["f1, f2"])
    parser.add_argument("--predictions_path", type=str, default=None)
    parser.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _parse_metrics(metrics: list[str]) -> list[str]:
    list_metrics = []

    for metric in metrics:
        list_metrics.extend([
            item.strip().lower()
            for item in metric.split(",")
            if item.strip()
        ])

    return list_metrics


async def main():
    args = parse_args()
    metrics = _parse_metrics(args.metrics)
    num_predict = args.num_predict if args.num_predict is not None else args.top_k
    if args.top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if args.max_token is not None and args.max_token <= 0:
        raise ValueError("max_token must be greater than 0")
    if num_predict <= 0:
        raise ValueError("num_predict must be greater than 0")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")
    if not metrics:
        raise ValueError("metrics must not be empty")

    POSTGRES_DB.init_db()

    # load resources
    _load_resources()

    evaluator = LegalEvaluator(metrics, num_predict)
    dataset = Dataset(args.dataset_path)

    logger.info(f"Loading data from {args.dataset_path}")
    data = dataset.load_data(label=True)

    if args.predictions_path:
        logger.info(f"Loading predictions from {args.predictions_path}")
        results = evaluator.load_predictions(args.predictions_path)
    else:
        from services.retrieve import LegalRetriever
        from services.datastore import LegalDataStore
        from services.embedding_model import bge_m3_model
        from services.llm.rerank_model import LLMReranker
        from services.model_client import BgeM3RerankerModelClient
        from services.rerank_model import BgeM3Reranker
        from main import retrieve_legal_docs, save_results

        retriever = LegalRetriever(LegalDataStore(args.collection_name), bge_m3_model)
        bge_reranker = BgeM3Reranker(BgeM3RerankerModelClient.get_instance())
        llm_reranker = LLMReranker(max_token=args.max_token)

        start_time = time.perf_counter()
        logger.info(
            f"Retrieving legal docs for {len(data)} queries with "
            f"top_k={args.top_k}, num_predict={num_predict}, "
            f"max_token={args.max_token}, batch_size={args.batch_size}"
        )
        results = await retrieve_legal_docs(
            retriever,
            data,
            args.top_k,
            args.threshold,
            detail=args.visualize,
            # bge_reranker=bge_reranker,
            # bge_rerank_batch_size=args.batch_size,
            llm_reranker=llm_reranker,
            num_predict=num_predict,
        )
        end_time = time.perf_counter()
        logger.info(f"Retrieved {len(results)} legal docs in {end_time - start_time} seconds")

        logger.info(f"Saving predictions to {args.output_dir}")
        save_results(results, args.output_dir)

    logger.info(f"Evaluating results with metrics={metrics}")
    eval_results = evaluator.evaluate(data, results)
    evaluator.save_results(eval_results, args.output_dir)

    if args.visualize:
        logger.info(f"Saving eval visualization to {args.output_dir}")
        visualize_path = LegalVisualizer().save_eval(data, results, eval_results, args.output_dir)
        logger.info(f"Saved eval visualization to {visualize_path}")

    for metric, score in eval_results["metrics"].items():
        logger.info(f"{metric}: {score:.4f}")

    logger.info(f"Saved eval results to {args.output_dir}")

    await POSTGRES_DB.close()
if __name__ == "__main__":
    asyncio.run(main())
