from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from radar.api.app import create_app
from radar.db import make_engine, make_session_factory
from radar.ingest.anonymizer import Anonymizer
from radar.ingest.csv_importer import import_csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_CSV = PROJECT_ROOT / "data" / "synthetic" / "demo_posts.csv"
TEST_SALT = "test-salt-0123456789abcdef"


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def session(db_path):
    s = make_session_factory(make_engine(db_path))()
    yield s
    s.close()


@pytest.fixture
def anonymizer():
    return Anonymizer(TEST_SALT)


@pytest.fixture
def loaded_client(db_path, session, anonymizer):
    """API client on a temporary database that contains the 20 demo posts."""
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    with TestClient(create_app(db_path)) as client:
        yield client
