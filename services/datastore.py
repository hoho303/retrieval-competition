import uuid

from datastore.models import DocumentWithScore
from datastore.providers import BgeM3QdrantDataStore
from schemas import LawDocumentPayload, LawDocumentPayloadFilter
from loguru import logger
from qdrant_client.http import models as rest

class LegalDataStore(BgeM3QdrantDataStore):
    UUID_NAMESPACE = uuid.UUID("5896d314-1e95-4a3a-b45a-945f9f0b541d")
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _convert_scored_point_to_document_with_score(self, scored_point: rest.ScoredPoint) -> DocumentWithScore:
        payload = scored_point.payload or {}
        return DocumentWithScore(
            payload=LawDocumentPayload.model_validate(payload),  # type: ignore
            score=scored_point.score,
        )

    def _convert_to_qdrant_filter(
        self,
        filter: LawDocumentPayloadFilter | None = None,
        ids: list[str] | None = None,
    ) -> rest.Filter | None:
        if filter is None and not ids:
            return None

        must_conditions: list[rest.Condition] = []

        if ids:
            must_conditions.append(
                rest.FieldCondition(
                    key="id",
                    match=rest.MatchAny(any=ids),
                )
            )

        if filter is not None:
            if filter.authority_level is not None:
                must_conditions.append(
                    rest.FieldCondition(
                        key="metadata.legal_ground.authority_level",
                        match=rest.MatchValue(value=filter.authority_level),
                    )
                )

            # === PHẦN MỚI: FILTER THEO KHOẢNG NGÀY ===
            if filter.effective_range:
                # Chỉ thêm điều kiện nếu có ít nhất start_date hoặc end_date
                if filter.effective_range.start_date is not None or filter.effective_range.end_date is not None:
                    must_conditions.append(
                        rest.Filter(
                            should=[
                                rest.FieldCondition(
                                    key="metadata.legal_ground.effective_date", # Key tương đối
                                    range=rest.Range(
                                        gte=filter.effective_range.start_date,
                                        lte=filter.effective_range.end_date
                                    )
                                ),
                                # rest.FieldCondition(
                                #     key="metadata.legal_ground.effective_date",
                                #     is_null=True,
                                # ),
                            ]
                        )
                    )

            if filter.expired_range:
                if filter.expired_range.start_date is not None or filter.expired_range.end_date is not None:
                    must_conditions.append(
                        rest.Filter(
                            should=[
                                rest.FieldCondition(
                                    key="metadata.legal_ground.expired_date",
                                    range=rest.Range(
                                        gte=filter.expired_range.start_date,
                                        lte=filter.expired_range.end_date
                                    )
                                ),
                                rest.FieldCondition(
                                    key="metadata.legal_ground.expired_date",
                                    is_null=True,
                                ),
                            ]
                        )
                    )
            if filter.published_range:
                # Chỉ thêm điều kiện nếu có ít nhất start_date hoặc end_date
                if filter.published_range.start_date is not None or filter.published_range.end_date is not None:
                    must_conditions.append(
                        rest.FieldCondition(
                            key="metadata.legal_ground.published_date", # Key tương đối
                            range=rest.Range(
                                gte=filter.published_range.start_date,
                                lte=filter.published_range.end_date
                            )
                        )
                    )

        if not must_conditions:
            return None

        return rest.Filter(must=must_conditions)

    def _convert_point_to_document(self, point: rest.PointStruct) -> DocumentWithScore:
        return DocumentWithScore(payload=LawDocumentPayload.model_validate(point.payload), score=1.0)
