import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, Text
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.orm import Mapped, mapped_column

from models.base import Base


class LawStructuredDocument(Base):
    __tablename__ = "law_structured_document"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    law_id: Mapped[int] = mapped_column(Integer)
    law_name: Mapped[str] = mapped_column(Text)
    structured_data: Mapped[dict] = mapped_column(JSON)
    document_metadata: Mapped[dict] = mapped_column("metadata", JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    progress: Mapped[float] = mapped_column(Float, nullable=True, default=0, index=True)
    progress_msg: Mapped[str | None] = mapped_column(Text, nullable=True)
    process_begin_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, index=True)
    process_duration: Mapped[float] = mapped_column(Float, nullable=True, default=0)

    status: Mapped[str | None] = mapped_column(Text, nullable=True)
