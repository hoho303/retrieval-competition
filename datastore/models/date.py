from pydantic import BaseModel


class RangeDate(BaseModel):
    start_date: int | None = None
    end_date: int | None = None
