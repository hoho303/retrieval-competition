from typing import Any

from pydantic import BaseModel

from .document import DocumentPayloadFilter, DocumentWithScore


class Query(BaseModel):
    query: str
    filter: DocumentPayloadFilter | None = None
    threshold: float | None = None
    top_k: int | None = 5


class BatchQuery(BaseModel):
    queries: list[Query]


class QueryWithEmbedding(Query):
    embedding: Any


class QueryResult(BaseModel):
    query: str
    results: list[DocumentWithScore]
