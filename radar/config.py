"""Settings read from the environment (.env file).

Secrets and paths come from the environment (.env); tunable parameters are constants at the bottom.

Environment settings:
- RADAR_SALT: secret used to hash identifiers. Lives only in .env, never in the repo.
- RADAR_DB_PATH: where the SQLite file is stored.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root (does nothing if the file does not exist).
load_dotenv(PROJECT_ROOT / ".env")

MIN_SALT_LENGTH = 16


def get_salt() -> str:
    """Return the anonymization salt, or stop with a clear error if it is missing or weak."""
    salt = os.environ.get("RADAR_SALT", "")
    if len(salt) < MIN_SALT_LENGTH or salt.startswith("change-me"):
        raise RuntimeError(
            "RADAR_SALT is missing or too short. Copy .env.example to .env and set a long "
            "random salt: python -c \"import secrets; print(secrets.token_hex(32))\""
        )
    return salt


def get_db_path() -> Path:
    """Return the path of the SQLite database file (relative paths are from the project root)."""
    path = Path(os.environ.get("RADAR_DB_PATH", "data/processed/radar.db"))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


# ---------------------------------------------------------------- tunable parameters (not secret)

# Near-duplicate detection (radar/nlp/dedup.py). Why these values: docs/DECISIONS.md, D2.
DEDUP_SHINGLE_SIZE = 5  # characters per shingle
DEDUP_THRESHOLD = 0.6  # Jaccard similarity at or above which two posts are "the same post"
