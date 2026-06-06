import asyncio
import os
import uuid
from typing import Any, Optional

from ..datastore import DataStore
from ..models import (
    Document,
    DocumentPayload,
    DocumentPayloadFilter,
    DocumentWithScore,
    Query,
    QueryResult,
    QueryWithEmbedding,
)
from dotenv import load_dotenv
from elasticsearch import AsyncElasticsearch
from elasticsearch.dsl import AsyncMultiSearch, AsyncSearch, Q
from elasticsearch.dsl.response import Hit
from elasticsearch.helpers import async_bulk
from loguru import logger

load_dotenv()

ELASTIC_URL = os.environ.get("ELASTIC_HOST_URL", "http://elasticsearch")
# QDRANT_URL = "192.168.150.78"
# QDRANT_PORT = os.environ.get("QDRANT_PORT", "9033")
ELASTIC_PORT = os.environ.get("ELASTIC_PORT", "9200")
ELASTIC_API_KEY = os.environ.get("ELASTIC_API_KEY")
ELASTIC_INDEX = os.environ.get("ELASTIC_INDEX", "test_collection")


class ESDataStore(DataStore):
    UUID_NAMESPACE = uuid.UUID("3896d314-1e95-4a3a-b45a-945f9f0b541d")

    _instance: Optional["ESDataStore"] = None
    _lock: asyncio.Lock | None = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, index_name: str):
        """
        Args:
            collection_name: Name of the collection to be used
            vector_size: Size of the embedding stored in a collection
            distance:
                Any of "Cosine" / "Euclid" / "Dot". Distance function to measure
                similarity
        """
        if getattr(self, "_initialized", False):
            return

        self.index_name = index_name or ELASTIC_INDEX
        logger.info(f"Elastic search index name: {self.index_name}")

        self.client = None
        self._setup_done = False
        self._initialized = True

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    async def create(
        cls, index_name: str, vector_size: int = 768, distance: str = "cosine", recreate_collection: bool = False
    ) -> "ESDataStore":
        async with cls._get_lock():
            instance = cls(index_name)

            if instance._setup_done and not recreate_collection:
                return instance

            await instance.get_client()
            await instance._set_up_collection(vector_size, distance, recreate_collection)
            instance._setup_done = True
            logger.info(f"Elastic search index {instance.index_name} set up successfully")

            return instance

    async def _upsert(self, docs: list[Document]) -> list[str]:
        """
        Takes in a list of documents and inserts them into the database.
        Return a list of document ids.
        """

        client = await self.get_client()

        points = [self._convert_document_to_point(doc) for doc in docs]

        _, errors = await async_bulk(client, points, index=self.index_name)

        if errors:
            logger.error(f"Failed to upsert {len(errors)} documents: {errors}")
            raise Exception(f"Failed to upsert {len(errors)} documents: {errors}")

        return [doc.payload.id for doc in docs]

    async def query_text(
        self,
        queries: list[Query],
    ) -> list[QueryResult]:
        client = await self.get_client()

        multi_search = AsyncMultiSearch().using(client).index(self.index_name)

        for query in queries:
            multi_search = multi_search.add(self._convert_query_to_text_search_request(query))

        responses = await multi_search.execute()

        return [
            QueryResult(
                query=query.query,
                results=[self._convert_hit_to_document_with_score(hit) for hit in response],
            )
            for query, response in zip(queries, responses, strict=False)
        ]

    async def _query(
        self,
        queries: list[QueryWithEmbedding],
    ) -> list[QueryResult]:
        client = await self.get_client()

        multi_search = AsyncMultiSearch().using(client).index(self.index_name)
        for query in queries:
            multi_search.add(self._convert_query_to_vector_search_request(query))

        responses = await multi_search.execute()

        return [
            QueryResult(
                query=query.query,
                results=[self._convert_hit_to_document_with_score(hit) for hit in response],
            )
            for query, response in zip(queries, responses, strict=False)
        ]

    async def _query_filter(self, filter: DocumentPayloadFilter) -> list[DocumentPayload]:
        client = await self.get_client()

        s = AsyncSearch().using(client).index(self.index_name)
        filter_query = self._convert_to_elasticsearch_filter(filter=filter)

        if filter_query:
            s = s.filter(filter_query)

        response = await s.execute()
        results = [self._convert_hit_to_document_payload(hit) for hit in response]
        return results

    async def delete(
        self,
        ids: list[str] | None = None,
        filter: DocumentPayloadFilter | None = None,
        delete_all: bool | None = None,
    ) -> bool:
        """
        Removes vectors by ids, filter, or everything in the datastore.
        Returns whether the operation was successful.
        """
        client = await self.get_client()

        if ids is None and filter is None and delete_all is None:
            raise ValueError("Please provide one of the parameters: ids, filter or delete_all.")

        if delete_all:
            await client.indices.delete(index=self.index_name)
        else:
            filter_query = self._convert_to_elasticsearch_filter(filter, ids)

        if not filter_query:
            return True

        s = AsyncSearch().using(client).index(self.index_name)
        await s.filter(filter_query).delete()

        return True

    async def get_client(self) -> AsyncElasticsearch:
        if self.client is None:
            self.client = AsyncElasticsearch(
                f"{ELASTIC_URL}:{ELASTIC_PORT}",
                api_key=ELASTIC_API_KEY,
            )
        return self.client

    def _normalize_query(self, pivot: int) -> dict[str, Any]:
        return {"source": "_score / (_score + params.pivot)", "params": {"pivot": pivot}}

    def _convert_document_to_point(self, document: Document) -> dict[str, Any]:
        return {
            "id": self._create_document_id(),
            "vector": document.embedding,  # type: ignore
            "payload": document.payload.model_dump(),
        }

    def _create_document_id(self, external_id: str | None = None) -> str:
        if external_id is None:
            return uuid.uuid4().hex
        return uuid.uuid5(self.UUID_NAMESPACE, str(external_id)).hex

    def _convert_query_to_vector_search_request(self, query: QueryWithEmbedding) -> AsyncSearch:
        return AsyncSearch()

    def _convert_query_to_text_search_request(self, query: Query) -> AsyncSearch:
        s = AsyncSearch().using(self.client).index(self.index_name)
        filter_query = self._convert_to_elasticsearch_filter(filter=query.filter)

        if filter_query:
            s = s.filter(filter_query)

        s = s[: query.top_k]

        return s.query(
            "script_score",
            query=Q("bool", must=[Q("match", **{"payload.text": query.query})]),
            script=self._normalize_query(pivot=1),
        )

    def _convert_to_elasticsearch_filter(
        self,
        filter: DocumentPayloadFilter | None = None,
        ids: list[str] | None = None,
    ) -> Any:
        if filter is None and ids is None:
            return None

        # Danh sách chứa các điều kiện filter
        filter_conditions = []

        # 1. Filtering by document ids list
        if ids and len(ids) > 0:
            filter_conditions.append(Q("terms", **{"payload.id": ids}))

        # 2. Filtering by specific filter object
        if isinstance(filter, DocumentPayloadFilter):
            # Kiểm tra not None để tránh query null
            if filter.id is not None:
                filter_conditions.append(Q("term", **{"payload.id": filter.id}))

            if filter.custom_filter is not None:
                logger.info(f"Custom filter: {filter.custom_filter}")

        if not filter_conditions:
            return None

        # Trả về Bool Query với ngữ cảnh 'filter'
        # Điều này tương đương với s.filter(...) trong code cũ (không tính điểm score, cache tốt hơn)
        return Q("bool", filter=filter_conditions)

    def _convert_hit_to_document_with_score(self, hit: Hit) -> DocumentWithScore:
        data = hit.to_dict()
        payload = data["payload"] or {}
        return DocumentWithScore(
            payload=DocumentPayload.model_validate(payload),  # type: ignore
            score=hit.meta.score,
        )

    def _convert_hit_to_document_payload(self, hit: Hit) -> DocumentPayload:
        data = hit.to_dict()
        payload = data["payload"] or {}
        return DocumentPayload.model_validate(payload)

    def _create_index_mapping(self, vector_size: int, distance: str) -> dict[str, Any]:
        mapping = {
            "mappings": {
                "properties": {
                    "id": {"type": "keyword"},
                    "vector": {"type": "dense_vector", "dims": vector_size, "index": True, "similarity": distance},
                    "payload": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "keyword"},
                            "text": {"type": "text"},
                            "metadata": {"type": "flattened"},
                        },
                    },
                }
            }
        }

        return mapping

    async def _set_up_collection(self, vector_size: int, distance: str, recreate_collection: bool) -> None:
        exists = await self.client.indices.exists(index=self.index_name)
        if exists:
            if recreate_collection:
                await self.client.indices.delete(index=self.index_name)
                logger.info(f"Elastic search index {self.index_name} deleted")
                await self.client.indices.create(
                    index=self.index_name, body=self._create_index_mapping(vector_size, distance)
                )
                logger.info(f"Elastic search index {self.index_name} created")
        else:
            await self.client.indices.create(
                index=self.index_name, body=self._create_index_mapping(vector_size, distance)
            )
            logger.info(f"Elastic search index {self.index_name} created")

    async def close(self) -> None:
        if self.client:
            await self.client.close()
            self.client = None

        type(self)._instance = None
        self._initialized = False
        self._setup_done = False
