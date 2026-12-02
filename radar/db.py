"""SQLite database: table definitions and helpers to open a session.

One table for now: `messages`. Every row is an ALREADY ANONYMIZED post.
There is deliberately no column for raw text.
"""

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

# Allowed values. Kept here so the importer, the API and the tests use the same lists.
LABELS = ("SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER")
LANGUAGES = ("ru", "kk", "mixed")
SOURCE_TYPES = ("news", "job_site", "telegram_public", "synthetic", "citizen_report")


class Base(DeclarativeBase):
    pass


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    text_anonymized: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(8), index=True)
    # Label that came with the source (e.g. a police warning quote is SUSPICIOUS by origin).
    label: Mapped[str | None] = mapped_column(String(32), index=True)
    source_type: Mapped[str] = mapped_column(String(32), index=True)
    # Pseudonym of the channel / site, e.g. "SRC_9f2c41d0". Never the real name.
    source_id: Mapped[str] = mapped_column(String(32), index=True)
    source_url_hash: Mapped[str | None] = mapped_column(String(64))
    timestamp: Mapped[datetime | None] = mapped_column(DateTime)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    # True only for records produced by the mock eGov connector (Phase 6).
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    # Labels given independently by annotator 1 and 2, and the adjudicated final label.
    annotator_1: Mapped[str | None] = mapped_column(String(32))
    annotator_2: Mapped[str | None] = mapped_column(String(32))
    final_label: Mapped[str | None] = mapped_column(String(32))
    dataset_version: Mapped[str] = mapped_column(String(32), index=True)
    # SHA-256 of the anonymized text. Used to skip exact re-imports of the same post.
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    # Messages that are exact or near duplicates share one cluster id (the smallest message id in
    # the cluster). Filled by `python -m radar.nlp.dedup`; the train/val/test split uses it.
    duplicate_cluster_id: Mapped[int | None] = mapped_column(Integer, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


def make_engine(db_path: Path) -> Engine:
    """Create the SQLite engine and make sure all tables exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    _add_missing_columns(engine)
    return engine


def _add_missing_columns(engine: Engine) -> None:
    """Databases created by an older version lack newer columns: add them (no data is lost).

    create_all() only creates missing TABLES, never missing columns. For a one-table project this
    small helper is simpler than a migration tool.
    """
    existing = {col["name"] for col in inspect(engine).get_columns("messages")}
    with engine.begin() as conn:
        for column in Message.__table__.columns:
            if column.name not in existing:
                column_type = column.type.compile(engine.dialect)
                conn.execute(text(f"ALTER TABLE messages ADD COLUMN {column.name} {column_type}"))


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)
