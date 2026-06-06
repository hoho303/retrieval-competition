import asyncio
import os
from abc import ABC, abstractmethod

from services.embedding_model import EmbeddingModel

from .models import (
    Document,
    DocumentPayload,
    DocumentPayloadFilter,
    Query,
    QueryResult,
    QueryWithEmbedding,
)

# Constants

EMBEDDINGS_BATCH_SIZE = int(
    os.environ.get("EMBEDDING_BATCH_SIZE", 128)
)  # The number of embeddings to request at a time


class DataStore(ABC):
    async def upsert(self, document_payloads: list[DocumentPayload], embedding_model: EmbeddingModel) -> list[str]:
        """
        Takes in a list of documents and inserts them into the database.
        First deletes all the existing vectors with the document id
        (if necessary, depends on the vector db), then inserts the new ones.
        Return a list of document ids.
        """

        # Delete any existing vectors for documents with the input document ids
        await asyncio.gather(
            *[
                self.delete(
                    filter=DocumentPayloadFilter(
                        id=payload.id,
                    ),
                    delete_all=False,
                )
                for payload in document_payloads
                if payload.id
            ]
        )

        text = [payload.text for payload in document_payloads]
        text_embeddings = await embedding_model.embedding_async(text, EMBEDDINGS_BATCH_SIZE)
        documents = [
            Document(id=payload.id, embedding=embedding, payload=payload)
            for payload, embedding in zip(document_payloads, text_embeddings, strict=False)
        ]

        return await self._upsert(documents)

    @abstractmethod
    async def _upsert(self, documents: list[Document]) -> list[str]:
        """
        Takes in a list of list of document chunks and inserts them into the database.
        Return a list of document ids.
        """

        raise NotImplementedError

    async def query(self, queries: list[Query], embedding_model: EmbeddingModel) -> list[QueryResult]:
        """
        Takes in a list of queries and filters and returns a list of query
        results with matching document chunks and scores.
        """
        # get a list of of just the queries from the Query list
        query_texts = [query.query for query in queries]
        query_embeddings = await embedding_model.embedding_async(query_texts, EMBEDDINGS_BATCH_SIZE)
        # hydrate the queries with embeddings
        queries_with_embeddings = [
            QueryWithEmbedding(
                query=query.query,
                filter=query.filter,
                top_k=query.top_k,
                embedding=embedding,
            )  ## change dict() to model_dump()
            for query, embedding in zip(queries, query_embeddings, strict=False)
        ]
        return await self._query(queries_with_embeddings)

    @abstractmethod
    async def _query(self, queries: list[QueryWithEmbedding]) -> list[QueryResult]:
        """
        Takes in a list of queries with embeddings and filters and returns a
        list of query results with matching document chunks and scores.
        """
        raise NotImplementedError

    async def query_filter(self, filter: DocumentPayloadFilter) -> QueryResult:
        """
        Takes in a filter and returns a list of query results with matching document chunks and scores.
        """
        return await self._query_filter(filter)

    @abstractmethod
    async def _query_filter(self, filter: DocumentPayloadFilter) -> QueryResult:
        """
        Takes in a list of queries with embeddings and filters and returns a
        list of query results with matching document chunks and scores.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete(
        self,
        ids: list[str] | None = None,
        filter: DocumentPayloadFilter | None = None,
        delete_all: bool | None = None,
    ) -> bool:
        """
        Removes vectors by ids, filter, or everything in the datastore.
        Multiple parameters can be used at once.
        Returns whether the operation was successful.
        """
        raise NotImplementedError
