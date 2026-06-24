from dataset import Dataset
import argparse
from services.retrieve import LegalRetriever
from services.visualize import LegalVisualizer
from typing import Any
from datastore.models import DocumentWithScore, Query, QueryResult
from services.datastore import LegalDataStore
from services.embedding_model import bge_m3_model
from services.llm.rerank_model import LLMReranker
from services.model_client import BgeM3RerankerModelClient
from services.rerank_model import BgeM3Reranker
import asyncio
from loguru import logger
from schemas import RetrievalResult
from pathlib import Path
from schemas import LawDocumentPayloadFilter
from dotenv import load_dotenv
import time
from datastore.models.date import RangeDate
from datastore.utils import to_unix_timestamp
from datetime import datetime, timedelta
from services.retrieve import LegalQuery, HydeQuery
from config.database import POSTGRES_DB
import json
from config.cfg import RESOURCES
import csv

load_dotenv()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="dataset/public.jsonl")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--collection_name", type=str, default="full_law_document")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max_token", type=int, default=14000)
    parser.add_argument("--num_predict", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()

def _load_resources():
    # load ids effective from file
    with open("data/not_effective_ids.txt", "r", encoding="utf-8") as file:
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

def _make_filter() -> LawDocumentPayloadFilter:
    return LawDocumentPayloadFilter(
        authority_level="NATIONAL",
        expired_range=RangeDate(
            start_date=to_unix_timestamp(datetime.now())
        ),
        effective_range=RangeDate(
            end_date=to_unix_timestamp(datetime.now())
        )
    )

def _parse_retrieval_result(
    data: list[dict], 
    query_results: list[QueryResult], 
    detail: bool = False
    ) -> list[RetrievalResult]:
    results = []
    for item, query_result in zip(data, query_results, strict=False):
        retrieved_doc_ids = []
        scores = []
        seen_doc_ids = set()
        for doc in query_result.results:
            metadata = doc.payload.metadata
            legal_ground = metadata.legal_ground.code
            if legal_ground in seen_doc_ids:
                continue

            seen_doc_ids.add(legal_ground)
            retrieved_doc_ids.append(legal_ground)
            scores.append(doc.score)
        results.append(RetrievalResult(
            query_id=item["id"],
            retrieved_doc_ids=retrieved_doc_ids,
            scores=scores,
            detail_results=query_result if detail else None
        ))
    return results


def _merge_query_results(query_results: list[QueryResult], top_k: int) -> tuple[QueryResult, dict[str, int], int]:
    docs_by_code = {}
    votes_by_code = {}
    for query_result in query_results:
        seen_codes = set()
        for doc in query_result.results:
            metadata = doc.payload.metadata
            legal_ground = metadata.legal_ground.code
            if legal_ground not in seen_codes:
                votes_by_code[legal_ground] = votes_by_code.get(legal_ground, 0) + 1
                seen_codes.add(legal_ground)
            if legal_ground not in docs_by_code or doc.score > docs_by_code[legal_ground].score:
                docs_by_code[legal_ground] = doc

    sorted_docs = sorted(
        docs_by_code.values(),
        key=lambda doc: (votes_by_code[doc.payload.metadata.legal_ground.code], doc.score),
        reverse=True
    )
    return (
        QueryResult(
            query="\n".join(query_result.query for query_result in query_results),
            results=sorted_docs[:top_k]
        ),
        votes_by_code,
        len(query_results),
    )
        

def _get_document_text(doc: DocumentWithScore) -> str:
    payload = doc.payload
    metadata = payload.metadata if payload is not None else None
    legal_ground = metadata.legal_ground if metadata is not None else None
    text = payload.text if payload is not None and payload.text is not None else ""
    if not text and legal_ground is not None:
        text = legal_ground.text or ""
    return text


def save_results(results: list[RetrievalResult], output_dir: str):
    # 1. Convert the directory string to a Path object (e.g., "results")
    base_dir = Path(output_dir)
    
    # 2. Create the directory if it doesn't exist yet
    base_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. Combine the directory with the filename
    file_path = base_dir / "predictions.jsonl"

    # 3. Write to the file
    with open(file_path, "w", encoding="utf-8") as f:
        for result in results:
            result_dict = result.model_dump()
            result_dict.pop("detail_results", None)
            f.write(json.dumps(result_dict, ensure_ascii=False) + "\n")

async def retrieve_legal_docs(
    retriever: LegalRetriever, 
    data: list[dict], 
    top_k: int = 5,
    threshold: float | None = None,
    detail: bool = False,
    bge_reranker: BgeM3Reranker | None = None,
    bge_rerank_batch_size: int = 16,
    llm_reranker: LLMReranker | None = None,
    num_predict: int | None = None,
    ) -> list[Any]:

    filter = _make_filter()
    num_predict = num_predict if num_predict is not None else top_k
    raw_queries = [item["input"] for item in data]

    time_start = time.perf_counter()
    query_groups = await HydeQuery().compile_batch(raw_queries, top_k=top_k, threshold=threshold, filter=filter)
    time_end = time.perf_counter()
    logger.info(f"HyDE Querying {len(raw_queries)} queries in {time_end - time_start} seconds")
    queries = [
        query
        for query_group in query_groups
        for query in query_group
    ]

    time_start = time.perf_counter()
    retrieve_results = await retriever.retrieve_batch(queries) if queries else []
    time_end = time.perf_counter()
    logger.info(f"Retrieving {len(queries)} queries in {time_end - time_start} seconds")

    # BGE Rerank: mỗi hyde_query với list documents retrieve ra của nó
    if bge_reranker is not None:
        logger.info(f"BGE Reranking {len(queries)} hyde queries")
        time_start = time.perf_counter()
        rerank_queries = []
        rerank_query_results = []
        documents_by_query = []
        for hyde_query, query_result in zip(queries, retrieve_results, strict=False):
            if not query_result.results:
                continue
            rerank_queries.append(hyde_query.query)
            rerank_query_results.append(query_result)
            documents_by_query.append([
                _get_document_text(doc)
                for doc in query_result.results
            ])

        if rerank_query_results:
            bge_rerank_results = await bge_reranker.rerank_batch(
                rerank_queries,
                documents_by_query,
                batch_size=bge_rerank_batch_size,
            )
            for query_result, bge_rerank_result in zip(
                rerank_query_results,
                bge_rerank_results,
                strict=False,
            ):
                reranked_docs = []
                for index, score in zip(
                    bge_rerank_result["indices"],
                    bge_rerank_result["scores"],
                    strict=False,
                ):
                    doc = query_result.results[int(index)]
                    doc.score = float(score)
                    reranked_docs.append(doc)
                query_result.results = reranked_docs
        time_end = time.perf_counter()
        logger.info(f"BGE Reranking {len(queries)} hyde queries in {time_end - time_start} seconds")

    query_results = []
    vote_counts_by_query = []
    source_query_counts = []
    start_index = 0
    for query_group in query_groups:
        end_index = start_index + len(query_group)
        merged_query_result, votes_by_code, source_query_count = _merge_query_results(
            retrieve_results[start_index:end_index],
            top_k
        )
        query_results.append(merged_query_result)
        vote_counts_by_query.append(votes_by_code)
        source_query_counts.append(source_query_count)
        start_index = end_index

    # LLM Rerank
    if llm_reranker is not None:
        logger.info(f"LLM Reranking {len(query_results)} queries")
        time_start = time.perf_counter()
        query_results = await llm_reranker.rerank_batch(
            query_results,
            raw_queries,
            vote_counts_by_query=vote_counts_by_query,
            source_query_counts=source_query_counts,
            max_results_by_query=[num_predict] * len(query_results),
        )
        time_end = time.perf_counter()
        logger.info(f"LLM Reranking {len(query_results)} queries in {time_end - time_start} seconds")

    for query_result in query_results:
        query_result.results = query_result.results[:num_predict]
    
    results = _parse_retrieval_result(data, query_results, detail)
    return results

async def main():
    args = parse_args()
    num_predict = args.num_predict if args.num_predict is not None else args.top_k
    if args.top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if args.max_token is not None and args.max_token <= 0:
        raise ValueError("max_token must be greater than 0")
    if num_predict <= 0:
        raise ValueError("num_predict must be greater than 0")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    POSTGRES_DB.init_db()

    # Load other resources
    _load_resources()

    dataset = Dataset(args.dataset_path)

    logger.info(f"Loading data from {args.dataset_path}")
    # {"id": "1", "input": "What is the capital of France?"}
    data = dataset.load_data()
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

    logger.info(f"Saving results to {args.output_dir}")
    save_results(results, args.output_dir)
    logger.info(f"Saved results to {args.output_dir}")

    if args.visualize:
        logger.info(f"Saving visualization to {args.output_dir}")
        visualize_path = LegalVisualizer().save_predictions(data, results, args.output_dir)
        logger.info(f"Saved visualization to {visualize_path}")

    await POSTGRES_DB.close()

if __name__ == "__main__":
    asyncio.run(main())
