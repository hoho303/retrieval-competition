from config.database import POSTGRES_DB
from sqlalchemy.ext.asyncio import AsyncSession
from models.law_structured_document import LawStructuredDocument
from loguru import logger
from sqlalchemy import select, or_

class LawRepository:
    @POSTGRES_DB.open_session
    async def get_by_law_ids(self, law_ids: list[int], session: AsyncSession) -> tuple[bool, list[LawStructuredDocument] | None]:
        try:
            stmt = select(LawStructuredDocument).filter(LawStructuredDocument.law_id.in_(law_ids))
            objs = await session.scalars(stmt)
            objs = objs.all()
            return True, objs
        except Exception as e:
            logger.error(f"Error getting law structured documents by law ids: {e}")
            return False, None

    @POSTGRES_DB.open_session
    async def get_not_effective_laws(self, law_ids: list[int], session: AsyncSession) -> tuple[bool, list[LawStructuredDocument] | None]:
        try:
            # Sử dụng where() thay vì filter() và dùng .astext cho trường JSON
            stmt = select(LawStructuredDocument).where(
                LawStructuredDocument.law_id.in_(law_ids),
                or_(
                    LawStructuredDocument.document_metadata == None,
                    LawStructuredDocument.document_metadata['status'].astext != "1"
                )
            )
            objs = await session.scalars(stmt)
            objs = objs.all()
            return True, objs
        except Exception as e:
            logger.error(f"Error getting law structured document by law id: {e}")
            return False, None