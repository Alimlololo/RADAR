"""Pydantic models: the exact shape of what the API returns."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class HealthOut(BaseModel):
    status: str
    version: str
    database: str
    messages: int


class MessageOut(BaseModel):
    # from_attributes=True lets Pydantic read fields straight from a SQLAlchemy row.
    model_config = ConfigDict(from_attributes=True)

    id: int
    text_anonymized: str
    language: str
    label: str | None
    source_type: str
    source_id: str
    source_url_hash: str | None
    timestamp: datetime | None
    is_synthetic: bool
    is_simulated: bool
    annotator_1: str | None
    annotator_2: str | None
    final_label: str | None
    dataset_version: str


class MessagesPage(BaseModel):
    items: list[MessageOut]
    total: int
    page: int
    page_size: int
