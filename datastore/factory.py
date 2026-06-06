from .datastore import DataStore
from loguru import logger

DATASTORE = "qdrant"


async def get_datastore(collection_name: str | None = None, datastore: str = "term_qdrant") -> DataStore:
    # datastore = os.environ.get("DATASTORE")
    logger.info(f"Using vectorstore: {datastore}")
    assert datastore is not None

    match datastore:
        case "qdrant":
            from .providers.qdrant_datatore import QdrantDataStore

            return QdrantDataStore(collection_name=collection_name)

        case "file_qdrant":
            from .providers.qdrant_datatore import FileDataStore

            return FileDataStore(collection_name=collection_name)

        case "bge_m3_qdrant":
            from .providers.qdrant_datatore import BgeM3QdrantDataStore

            return BgeM3QdrantDataStore(collection_name=collection_name)

        case _:
            raise ValueError(
                f"Unsupported vector database: {datastore}. "
                "Try one of the following: llama, elasticsearch, pinecone, "
                "weaviate, milvus, zilliz, redis, azuresearch, or qdrant"
            )
