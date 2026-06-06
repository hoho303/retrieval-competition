from typing import Any

from pydantic import BaseModel


class DocumentMetadata(BaseModel):
    created_at: int | None = None


class DocumentPayload(BaseModel):
    id: str | None = None
    text: str | None = None
    metadata: Any | None = None


class Document(BaseModel):
    id: str | None = None
    embedding: Any | None = None
    payload: DocumentPayload | None = None


class DocumentPayloadFilter(BaseModel):
    id: str | None = None
    custom_filter: dict | None = None
    # metadata: Optional[DocumentMetadata] = None


class DocumentWithScore(Document):
    embedding: Any | None = None
    score: float
