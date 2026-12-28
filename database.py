import logging
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from config import (
    DATABASE_PATH,
    GEMINI_RPD_LIMIT,
    GEMINI_RPM_LIMIT,
    REFERENCE_DIR,
    UPLOAD_DIR,
)


logger = logging.getLogger(__name__)


class DatabaseInitializationError(RuntimeError):
    pass


class GeminiRateLimitError(RuntimeError):
    def __init__(self, message: str, retry_after: float = 0):
        self.retry_after = retry_after
        super().__init__(message)


@contextmanager
def get_connection():
    connection = None
    try:
        DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(DATABASE_PATH, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
    except (sqlite3.Error, OSError):
        logger.exception("SQLite operation failed (database=%s)", DATABASE_PATH)
        raise
    finally:
        if connection is not None:
            connection.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    document_type TEXT NOT NULL,
    upload_date TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    reference_approved INTEGER NOT NULL DEFAULT 0,
    extraction_status TEXT NOT NULL DEFAULT 'Pending',
    extraction_message TEXT
);
CREATE TABLE IF NOT EXISTS extracted_content (
    content_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    location_type TEXT,
    location_number INTEGER,
    section_heading TEXT,
    extracted_text TEXT NOT NULL,
    FOREIGN KEY(document_id) REFERENCES documents(document_id)
);
CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    original_statement TEXT NOT NULL,
    topic TEXT,
    claim_type TEXT,
    source_location TEXT,
    FOREIGN KEY(document_id) REFERENCES documents(document_id)
);
CREATE TABLE IF NOT EXISTS audits (
    audit_id TEXT PRIMARY KEY,
    created_date TEXT NOT NULL,
    status TEXT NOT NULL,
    documents_analyzed TEXT NOT NULL,
    reference_snapshot TEXT NOT NULL,
    total_claims INTEGER NOT NULL DEFAULT 0,
    api_request_count INTEGER NOT NULL DEFAULT 0,
    provider_used TEXT NOT NULL DEFAULT 'Gemini'
);
CREATE TABLE IF NOT EXISTS audit_findings (
    finding_id TEXT PRIMARY KEY,
    audit_id TEXT NOT NULL,
    claim_id TEXT,
    classification TEXT NOT NULL,
    severity TEXT NOT NULL,
    issue_category TEXT,
    explanation TEXT,
    suggested_correction TEXT,
    evidence_references TEXT,
    review_status TEXT NOT NULL DEFAULT 'Unreviewed',
    FOREIGN KEY(audit_id) REFERENCES audits(audit_id),
    FOREIGN KEY(claim_id) REFERENCES claims(claim_id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_type ON documents(reference_approved);
CREATE INDEX IF NOT EXISTS idx_claims_document ON claims(document_id);
CREATE INDEX IF NOT EXISTS idx_findings_audit ON audit_findings(audit_id);
CREATE TABLE IF NOT EXISTS gemini_api_requests (
    request_id INTEGER PRIMARY KEY AUTOINCREMENT,
    requested_at REAL NOT NULL,
    audit_id TEXT,
    model TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gemini_requests_time ON gemini_api_requests(requested_at);
CREATE INDEX IF NOT EXISTS idx_gemini_requests_audit ON gemini_api_requests(audit_id);
CREATE TABLE IF NOT EXISTS gemini_daily_blocks (
    pacific_date TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS verification_cache (
    cache_key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    result_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def initialize_database():
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        with get_connection() as connection:
            connection.executescript(SCHEMA)
            audit_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(audits)")
            }
            if "api_request_count" not in audit_columns:
                connection.execute(
                    "ALTER TABLE audits ADD COLUMN api_request_count INTEGER NOT NULL DEFAULT 0"
                )
            if "provider_used" not in audit_columns:
                connection.execute(
                    "ALTER TABLE audits ADD COLUMN provider_used TEXT NOT NULL DEFAULT 'Gemini'"
                )
            connection.commit()
    except (sqlite3.Error, OSError) as exc:
        raise DatabaseInitializationError(
            "Could not initialize SQLite storage. Check the configured data directory "
            "and its write permissions."
        ) from exc


def fetch_all(query: str, parameters: tuple = ()) -> list[sqlite3.Row]:
    with get_connection() as connection:
        return [dict(row) for row in connection.execute(query, parameters).fetchall()]


def execute(query: str, parameters: tuple = ()) -> None:
    with get_connection() as connection:
        connection.execute(query, parameters)
        connection.commit()


def reserve_gemini_request(
    model: str,
    audit_id: str | None = None,
    now: float | None = None,
) -> float:
    """Reserve one GenerateContent request; return wait time when the RPM window is full."""
    current_time = time.time() if now is None else now
    pacific_now = datetime.fromtimestamp(current_time, timezone.utc).astimezone(
        ZoneInfo("America/Los_Angeles")
    )
    pacific_midnight = pacific_now.replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    day_start = pacific_midnight.astimezone(timezone.utc).timestamp()

    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        blocked = connection.execute(
            "SELECT reason FROM gemini_daily_blocks WHERE pacific_date=?",
            (pacific_midnight.date().isoformat(),),
        ).fetchone()
        if blocked:
            raise GeminiRateLimitError(blocked["reason"])
        daily_count = connection.execute(
            "SELECT COUNT(*) FROM gemini_api_requests WHERE requested_at >= ?",
            (day_start,),
        ).fetchone()[0]
        if daily_count >= GEMINI_RPD_LIMIT:
            raise GeminiRateLimitError(
                f"Gemini daily request limit reached ({GEMINI_RPD_LIMIT} requests). "
                "Requests resume after midnight Pacific time."
            )

        recent_requests = connection.execute(
            "SELECT requested_at FROM gemini_api_requests "
            "WHERE requested_at > ? ORDER BY requested_at",
            (current_time - 60,),
        ).fetchall()
        if len(recent_requests) >= GEMINI_RPM_LIMIT:
            wait_seconds = max(
                0.1,
                recent_requests[0]["requested_at"] + 60 - current_time,
            )
            connection.rollback()
            return wait_seconds

        connection.execute(
            "INSERT INTO gemini_api_requests(requested_at,audit_id,model) VALUES(?,?,?)",
            (current_time, audit_id, model),
        )
        connection.commit()
    return 0


def mark_gemini_daily_quota_exhausted(model: str, reason: str) -> None:
    pacific_date = datetime.now(timezone.utc).astimezone(
        ZoneInfo("America/Los_Angeles")
    ).date().isoformat()
    with get_connection() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO gemini_daily_blocks(pacific_date,model,reason) "
            "VALUES(?,?,?)",
            (pacific_date, model, reason[:500]),
        )
        connection.commit()


def gemini_requests_for_audit(audit_id: str) -> int:
    rows = fetch_all(
        "SELECT COUNT(*) AS request_count FROM gemini_api_requests WHERE audit_id=?",
        (audit_id,),
    )
    return int(rows[0]["request_count"])
