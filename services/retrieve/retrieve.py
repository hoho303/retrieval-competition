import asyncio
from abc import ABC, abstractmethod
from datastore.datastore import DataStore
from services.embedding_model import EmbeddingModel
from services.datastore import LegalDataStore
from datastore.models import Query, QueryResult
from loguru import logger
from repositories.law_repository import LawRepository
import time
from config.cfg import RESOURCES

class Retriever(ABC):
    def __init__(self, datastore: DataStore, embedding_model: EmbeddingModel):
        self.datastore = datastore
        self.embedding_model = embedding_model

    @abstractmethod
    async def retrieve(self, query: Query) -> QueryResult:
        raise NotImplementedError

class LegalRetriever(Retriever):
    def __init__(self, datastore: LegalDataStore, embedding_model: EmbeddingModel):
        super().__init__(datastore, embedding_model)
        self.law_repository = LawRepository()

    async def get_not_effective_law_ids(self, law_ids: list[int]) -> list[int]:
        start_time = time.perf_counter()
        success, law_ids = await self.law_repository.get_not_effective_law_ids(law_ids)
        if not success:
            return []
        end_time = time.perf_counter()
        logger.info(f"Get not effective law ids in {end_time - start_time} seconds")
        return law_ids

    async def get_not_effective_law_ids_from_resources(self, law_ids: list[int]) -> list[int]:
        return [law_id for law_id in law_ids if law_id in RESOURCES["not_effective_ids"]]

    # async def get_core_law_ids_from_resources(self, law_ids: list[int]) -> list[int]:
    #     return [law_id for law_id in law_ids if law_id in RESOURCES["core_law_ids"]]

    async def post_process(self, query_result: QueryResult) -> QueryResult:
        # Lấy ra các law_id từ query_result
        law_ids = [doc.payload.metadata.legal_ground.law_id for doc in query_result.results]
        law_ids = list(set(law_ids))

        # Lấy ra các law_structured_document không hiệu lực
        not_effective_law_ids = await self.get_not_effective_law_ids_from_resources(law_ids)
        # core_law_ids = await self.get_core_law_ids_from_resources(law_ids)

        filtered_docs = []
        count_not_effective = 0
        # count_not_core = 0
        for doc in query_result.results:
            metadata = doc.payload.metadata
            law_id = metadata.legal_ground.law_id

            if law_id in not_effective_law_ids:
                count_not_effective += 1
                continue

            # if law_id not in core_law_ids:
            #     count_not_core += 1
            #     continue

            # full_code = "<law_id>_<article>_<clause>_<point>_<other>"
            full_code = metadata.legal_ground.code

            try:
                split_codes = full_code.split("_")
                law_id = split_codes[0]
                article = split_codes[1]

                if len(split_codes) == 4:
                    article_code = f"{law_id}_{article}_0_0"
                else:
                    # Không lấy phụ lục...
                    continue
                    # other = split_codes[4:]
                    # other_code = "_".join(other)
                    # article_code = f"{law_id}_{article}_0_0_{other_code}"

                metadata.legal_ground.code = article_code
                doc.payload.metadata = metadata
                filtered_docs.append(doc)
            except Exception as e:
                logger.error(f"Error processing full_code: {full_code} - {e}")
                continue

        query_result.results = filtered_docs
        logger.info(f"Count not effective law ids: {count_not_effective}")
        # logger.info(f"Count not core law ids: {count_not_core}")
        return query_result

    async def retrieve(self, query: Query) -> QueryResult:
        query_result = await self.datastore.query([query], self.embedding_model)
        return await self.post_process(query_result[0])
    
    async def retrieve_batch(self, queries: list[Query]) -> list[QueryResult]:
        query_results = await self.datastore.query(queries, self.embedding_model)
        return await asyncio.gather(
            *(self.post_process(query_result) for query_result in query_results)
        )
