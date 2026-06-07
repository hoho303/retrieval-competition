from abc import ABC, abstractmethod
from datastore.datastore import DataStore
from services.embedding_model import EmbeddingModel
from services.datastore import LegalDataStore
from datastore.models import Query, QueryResult
from loguru import logger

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

    def post_process(self, query_result: QueryResult) -> list[QueryResult]:
        for doc in query_result.results:
            metadata = doc.payload.metadata
            # full_code = "<law_id>_<article>_<clause>_<point>_<other>"
            full_code = metadata.legal_ground.code

            try:
                split_codes = full_code.split("_")
                law_id = split_codes[0]
                article = split_codes[1]

                if len(split_codes) == 4:
                    article_code = f"{law_id}_{article}_0_0"
                else:
                    other = split_codes[4:]
                    other_code = "_".join(other)
                    article_code = f"{law_id}_{article}_0_0_{other_code}"

                metadata.legal_ground.code = article_code
                doc.payload.metadata = metadata
            except Exception as e:
                logger.error(f"Error processing full_code: {full_code} - {e}")
                continue

        return query_result

    async def retrieve(self, query: Query) -> QueryResult:
        query_result = await self.datastore.query([query], self.embedding_model)
        return self.post_process(query_result[0])
    
    async def retrieve_batch(self, queries: list[Query]) -> list[QueryResult]:
        query_results = await self.datastore.query(queries, self.embedding_model)
        return [self.post_process(query_result) for query_result in query_results]