import asyncio
import os
import uuid

from ..datastore import DataStore
from ..models import (
    Document,
    DocumentPayload,
    DocumentPayloadFilter,
    DocumentWithScore,
    QueryResult,
    QueryWithEmbedding,
)
from dotenv import load_dotenv
from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as rest
from qdrant_client.http.models import PayloadSchemaType

load_dotenv()

QDRANT_URL = os.environ.get("QDRANT_HOST_URL", "http://localhost")
QDRANT_PORT = os.environ.get("QDRANT_PORT", "6333")
QDRANT_GRPC_PORT = os.environ.get("QDRANT_GRPC_PORT", "6334")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "test_collection")


class QdrantDataStore(DataStore):
    UUID_NAMESPACE = uuid.UUID("3896d314-1e95-4a3a-b45a-945f9f0b541d")
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            # Tạo instance duy nhất
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        collection_name: str | None = None,
        vector_size: int = 768,
        distance: str = "Cosine",
        is_recreate_collection: bool = False,
    ):
        """
        Args:
            collection_name: Name of the collection to be used
            vector_size: Size of the embedding stored in a collection
            distance:
                Any of "Cosine" / "Euclid" / "Dot". Distance function to measure
                similarity
        """
        if getattr(self, "_init_done", False):
            return

        self.collection_name = collection_name or QDRANT_COLLECTION
        self._vector_size = vector_size
        self._distance = distance
        self._is_recreate_collection = is_recreate_collection
        self._client: AsyncQdrantClient | None = None
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._init_done = True

    async def _ensure_initialized(self) -> None:
        """Lazy init: tạo AsyncQdrantClient và setup collection khi cần."""
        if self._initialized:
            return

        async with self._init_lock:
            # Double-check sau khi acquire lock
            if self._initialized:
                return

            self._client = AsyncQdrantClient(
                url=QDRANT_URL,
                port=int(QDRANT_PORT),
                grpc_port=int(QDRANT_GRPC_PORT),
                api_key=QDRANT_API_KEY,
                prefer_grpc=True,
                timeout=100,
            )

            logger.info(f"Qdrant collection name: {self.collection_name}")
            await self._set_up_collection(self._vector_size, self._distance, self._is_recreate_collection)
            self._initialized = True

    async def _ensure_collection_exists(self) -> None:
        """Đảm bảo client đã init VÀ collection tồn tại trước mọi operation."""
        await self._ensure_initialized()

        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            logger.warning(f"Collection '{self.collection_name}' not found, auto-creating...")
            distance = rest.Distance[self._distance.upper()]
            await self._create_collection(distance, self._vector_size)

    @property
    def client(self) -> AsyncQdrantClient:
        """Truy cập client (phải gọi _ensure_initialized trước)."""
        if self._client is None:
            raise RuntimeError(
                "QdrantDataStore chưa được khởi tạo. Hãy gọi await _ensure_initialized() trước khi sử dụng client."
            )
        return self._client

    async def _upsert(self, docs: list[Document]) -> list[str]:
        """
        Takes in a list of documents and inserts them into the database.
        Return a list of document ids.
        """
        await self._ensure_initialized()

        points = [self._convert_document_to_point(doc) for doc in docs]

        await self.client.upsert(
            collection_name=self.collection_name,
            points=points,  # type: ignore
            wait=True,
        )

        return [doc.payload.id for doc in docs]

    async def _query(
        self,
        queries: list[QueryWithEmbedding],
    ) -> list[QueryResult]:
        """
        Takes in a list of queries with embeddings and filters and returns a
        list of query results with matching document chunks and scores.
        """
        await self._ensure_initialized()

        search_requests = [self._convert_query_to_search_request(query) for query in queries]

        results = await self.client.query_batch_points(collection_name=self.collection_name, requests=search_requests)

        return [
            QueryResult(
                query=query.query,
                results=[self._convert_scored_point_to_document_with_score(point) for point in result.points],
            )
            for query, result in zip(queries, results, strict=False)
        ]

    async def _query_filter(self, filter: DocumentPayloadFilter) -> list[Document]:
        await self._ensure_initialized()

        results = await self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=self._convert_to_qdrant_filter(filter, None),
            limit=10000,
        )
        return [self._convert_point_to_document(item) for item in results[0]]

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
        await self._ensure_initialized()

        if ids is None and filter is None and delete_all is None:
            raise ValueError("Please provide one of the parameters: ids, filter or delete_all.")
        points_selector = rest.Filter() if delete_all else self._convert_to_qdrant_filter(filter, ids)

        if not points_selector:
            return "completed"

        response = await self.client.delete(
            collection_name=self.collection_name,
            points_selector=points_selector,  # type: ignore
        )

        return response.status == "completed"

    def _convert_document_to_point(self, document: Document) -> rest.PointStruct:
        return rest.PointStruct(
            id=self._create_document_id(document.id),
            vector=document.embedding,  # type: ignore
            payload=document.payload.model_dump(),
        )

    def _create_document_id(self, external_id: str | None) -> str:
        if external_id is None:
            return uuid.uuid4().hex
        return uuid.uuid5(self.UUID_NAMESPACE, str(external_id)).hex

    def _convert_query_to_search_request(self, query: QueryWithEmbedding) -> rest.QueryRequest:
        return rest.QueryRequest(
            query=query.embedding,
            filter=self._convert_to_qdrant_filter(query.filter),
            limit=query.top_k,  # type: ignore
            with_payload=True,
            with_vector=False,
            params=rest.SearchParams(
                hnsw_ef=512,
            ),
        )

    def _convert_to_qdrant_filter(
        self,
        filter: DocumentPayloadFilter | None = None,
        ids: list[str] | None = None,
    ) -> rest.Filter | None:
        if filter is None and not ids:
            return None
        must_conditions: list[rest.FieldCondition] = []
        # Filtering by document ids
        if ids and len(ids) > 0:
            for id in ids:
                must_conditions.append(
                    rest.FieldCondition(
                        key="metadata.id",
                        match=rest.MatchValue(value=id),
                    )
                )

        if filter is not None and filter.id is not None:
            must_conditions.append(
                rest.FieldCondition(
                    key="metadata.id",
                    match=rest.MatchValue(value=filter.id),
                )
            )

        if not must_conditions:
            return None

        return rest.Filter(must=must_conditions)

    def _convert_scored_point_to_document_with_score(self, scored_point: rest.ScoredPoint) -> DocumentWithScore:
        payload = scored_point.payload or {}
        return DocumentWithScore(
            payload=DocumentPayload.model_validate(payload),  # type: ignore
            score=scored_point.score,
        )

    def _convert_point_to_document(self, point: rest.PointStruct) -> Document:
        return DocumentWithScore(payload=DocumentPayload.model_validate(point.payload), score=1.0)

    async def _set_up_collection(self, vector_size: int, distance: str, is_recreate_collection: bool) -> None:
        distance = rest.Distance[distance.upper()]

        if is_recreate_collection:
            await self._recreate_collection(distance, vector_size)
            return

        # Kiểm tra collection đã tồn tại chưa.
        exists = await self.client.collection_exists(self.collection_name)

        if not exists:
            logger.info(f"Collection '{self.collection_name}' not found, creating...")
            await self._create_collection(distance, vector_size)
            return

        # Collection đã tồn tại → validate config
        collection_info = await self.client.get_collection(self.collection_name)
        current_distance = collection_info.config.params.vectors.distance  # type: ignore
        current_vector_size = collection_info.config.params.vectors.size  # type: ignore

        if current_distance != distance:
            raise ValueError(
                f"Collection '{self.collection_name}' already exists in Qdrant, "
                f"but it is configured with a similarity '{current_distance.name}'. "
                f"If you want to use that collection, but with a different "
                f"similarity, please set `is_recreate_collection=True` argument."
            )

        if current_vector_size != vector_size:
            raise ValueError(
                f"Collection '{self.collection_name}' already exists in Qdrant, "
                f"but it is configured with a vector size '{current_vector_size}'. "
                f"If you want to use that collection, but with a different "
                f"vector size, please set `is_recreate_collection=True` argument."
            )

        # logger.info(f"Collection '{self.collection_name}' already exists, config validated.")

    async def _create_collection(self, distance: rest.Distance, vector_size: int) -> None:
        """Tạo collection mới với config và payload indexes."""
        try:
            await self.client.create_collection(
                self.collection_name,
                vectors_config=rest.VectorParams(
                    size=vector_size,
                    distance=distance,
                ),
            )
        except Exception as exc:
            # Multiple workers can attempt create concurrently.
            exists = await self.client.collection_exists(self.collection_name)

            if not exists:
                raise

            logger.warning(f"Collection '{self.collection_name}' was created concurrently by another worker: {exc}")

            return

        await self._create_payload_indexes()
        await self._verify_collection_created()
        logger.info(f"Collection '{self.collection_name}' created successfully.")

    async def _recreate_collection(self, distance: rest.Distance, vector_size: int) -> None:
        """Xóa và tạo lại collection."""
        await self.client.recreate_collection(
            self.collection_name,
            vectors_config=rest.VectorParams(
                size=vector_size,
                distance=distance,
            ),
        )
        await self._create_payload_indexes()
        await self._verify_collection_created()
        logger.info(f"Collection '{self.collection_name}' recreated successfully.")

    async def _verify_collection_created(self, max_retries: int = 5, delay: float = 0.5) -> None:
        """Poll để xác nhận collection đã thực sự sẵn sàng sau khi tạo."""
        for attempt in range(1, max_retries + 1):
            exists = await self.client.collection_exists(self.collection_name)
            if exists:
                return
            logger.warning(f"Collection '{self.collection_name}' chưa sẵn sàng, retry {attempt}/{max_retries}...")
            await asyncio.sleep(delay)

        raise RuntimeError(f"Collection '{self.collection_name}' không thể tạo được sau {max_retries} lần thử.")

    async def _create_payload_indexes(self) -> None:
        """Tạo payload indexes cho collection."""
        # Index cho document_id metadata, dùng để xóa document entries
        try:
            await self.client.create_payload_index(
                self.collection_name,
                field_name="metadata.document_id",
                field_type=PayloadSchemaType.KEYWORD,
            )
        except Exception as exc:
            if not self._is_resource_already_exists_error(exc):
                raise
            logger.debug(
                f"Payload index 'metadata.document_id' already exists in '{self.collection_name}', skip create."
            )

        # Index cho created_at, tăng tốc lookup theo range filters
        try:
            await self.client.create_payload_index(
                self.collection_name,
                field_name="created_at",
                field_schema=PayloadSchemaType.INTEGER,
            )
        except Exception as exc:
            if not self._is_resource_already_exists_error(exc):
                raise
            logger.debug(f"Payload index 'created_at' already exists in '{self.collection_name}', skip create.")

    def _is_resource_already_exists_error(self, exc: Exception) -> bool:
        """Best-effort detection for concurrent create conflicts from Qdrant responses."""
        message = str(exc).lower()
        return (
            "already exists" in message
            or "already created" in message
            or "status code: 409" in message
            or "http 409" in message
            or "conflict" in message
        )


class BgeM3QdrantDataStore(QdrantDataStore):
    UUID_NAMESPACE = uuid.UUID("4896d314-1e95-4a3a-b45a-945f9f0b541d")
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _convert_document_to_point(self, document: Document) -> rest.PointStruct:
        embedding = document.embedding
        vector = {}
        if isinstance(embedding, dict):
            if "dense" in embedding:
                vector["dense"] = embedding["dense"]
            if "colbert" in embedding:
                vector["colbert"] = embedding["colbert"]
            if "sparse" in embedding:
                vector["sparse"] = rest.SparseVector(
                    indices=embedding["sparse"]["indices"],
                    values=embedding["sparse"]["values"],
                )
        else:
            vector = embedding

        return rest.PointStruct(
            id=self._create_document_id(document.id),
            vector=vector,
            payload=document.payload.model_dump(),
        )

    def _convert_query_to_search_request(self, query: QueryWithEmbedding) -> rest.QueryRequest:
        # Set up prefetch for hybrid search
        prefetch = [
            rest.Prefetch(query=query.embedding["sparse"], using="sparse", limit=query.top_k + 10),
            rest.Prefetch(query=query.embedding["dense"], using="dense", limit=query.top_k + 10),
        ]

        fusion_query = rest.FusionQuery(fusion=rest.Fusion.RRF)

        return rest.QueryRequest(
            prefetch=prefetch,
            query=fusion_query,
            filter=self._convert_to_qdrant_filter(query.filter),
            limit=query.top_k,  # type: ignore
            score_threshold=query.threshold,
            with_payload=True,
            with_vector=False,
            params=rest.SearchParams(
                hnsw_ef=512,
            ),
        )

        # # only use dense vector
        # return rest.QueryRequest(
        #     query=query.embedding["dense"],
        #     using="dense",
        #     filter=self._convert_to_qdrant_filter(query.filter),
        #     limit=query.top_k,  # type: ignore
        #     with_payload=True,
        #     with_vector=False,
        #     params=rest.SearchParams(
        #         hnsw_ef=512,
        #     ),
        # )

    async def _set_up_collection(self, vector_size: int, distance: str, is_recreate_collection: bool) -> None:
        distance_obj = rest.Distance[distance.upper()]

        if is_recreate_collection:
            await self._recreate_collection(distance_obj, vector_size)
            return

        # Kiểm tra collection đã tồn tại chưa
        exists = await self.client.collection_exists(self.collection_name)

        if not exists:
            logger.info(f"Collection '{self.collection_name}' not found, creating...")
            await self._create_collection(distance_obj, vector_size)
            return

        # Collection đã tồn tại → validate named vectors cho BGE M3
        collection_info = await self.client.get_collection(self.collection_name)
        current_vectors = collection_info.config.params.vectors

        if not isinstance(current_vectors, dict) or "dense" not in current_vectors or "colbert" not in current_vectors:
            logger.warning(f"Collection '{self.collection_name}' exists but missing BGE M3 vectors, recreating...")
            await self._recreate_collection(distance_obj, vector_size)
            return

        logger.info(f"Collection '{self.collection_name}' already exists, config validated.")

    def _get_vectors_config(self, distance: rest.Distance, vector_size: int) -> dict:
        """Config vectors cho BGE M3 (dense + colbert + sparse)."""
        return {
            "dense": rest.VectorParams(
                size=vector_size,
                distance=distance,
            ),
            "colbert": rest.VectorParams(
                size=vector_size,
                distance=distance,
                multivector_config=rest.MultiVectorConfig(comparator=rest.MultiVectorComparator.MAX_SIM),
            ),
        }

    async def _create_collection(self, distance: rest.Distance, vector_size: int) -> None:
        """Tạo collection mới với config BGE M3."""
        try:
            await self.client.create_collection(
                self.collection_name,
                vectors_config=self._get_vectors_config(distance, vector_size),
                sparse_vectors_config={"sparse": rest.SparseVectorParams()},
            )
        except Exception as exc:
            # Multiple workers can attempt create concurrently.
            exists = await self.client.collection_exists(self.collection_name)
            if not exists:
                raise
            logger.warning(f"Collection '{self.collection_name}' was created concurrently by another worker: {exc}")

        await self._create_payload_indexes()
        await self._verify_collection_created()
        logger.info(f"Collection '{self.collection_name}' created successfully.")

    async def _recreate_collection(self, distance: rest.Distance, vector_size: int) -> None:
        """Xóa và tạo lại collection với config BGE M3."""
        await self.client.recreate_collection(
            self.collection_name,
            vectors_config=self._get_vectors_config(distance, vector_size),
            sparse_vectors_config={"sparse": rest.SparseVectorParams()},
        )
        await self._create_payload_indexes()
        await self._verify_collection_created()
        logger.info(f"Collection '{self.collection_name}' recreated successfully.")
