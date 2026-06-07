from datetime import datetime

from pydantic import BaseModel, Field
from typing import Any

from datastore.utils import to_unix_timestamp
from datastore.models import DocumentMetadata, DocumentPayload, DocumentPayloadFilter
from datastore.models.date import RangeDate


class LegalGround(BaseModel):
    law_id: int | None = Field(default=None)
    code: str | None = Field(default=None)
    text: str | None = Field(default=None)
    authority_level: str | None = Field(default=None)
    has_table: bool | None = Field(default=None)
    has_relation: bool | None = Field(default=None)
    published_date: int | None = Field(default=None)
    effective_date: int | None = Field(default=None)
    expired_date: int | None = Field(default=None)
    bookmark_code: list[str] | None = Field(default=None)


class LawDocumentMetadata(DocumentMetadata):
    document_id: str | None = Field(default=None)
    legal_ground: LegalGround | None = Field(default=None)
    created_at: int | None = Field(default=to_unix_timestamp(datetime.now()))
    # reference_text: Optional[str] = Field(default=None)
    status: int | None = Field(default=None)


class LawDocumentPayload(DocumentPayload):
    id: str | None = Field(default=None)
    text: str | None = Field(default=None)
    metadata: LawDocumentMetadata | None = Field(default=None)
    created_at: int | None = Field(default=to_unix_timestamp(datetime.now()))


class LawDocumentPayloadFilter(DocumentPayloadFilter):
    law_id: int | None = Field(default=None)
    authority_level: str | None = Field(default=None)
    effective_range: RangeDate | None = Field(default=None)
    expired_range: RangeDate | None = Field(default=None)
    published_range: RangeDate | None = Field(default=None)

class TaskResult(BaseModel):
    query_id: str | None = Field(default=None, description="ID of the query")
    detail_results: Any | None = Field(default=None, description="Detail results for visualization")

class RetrievalResult(TaskResult):
    retrieved_doc_ids: list[str] = Field(default=[], description="Retrieved codes")
    scores: list[float] = Field(default=[], description="Scores of the retrieved codes")
