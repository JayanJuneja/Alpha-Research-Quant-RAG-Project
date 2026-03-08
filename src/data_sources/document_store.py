"""
SQLite-backed document metadata store.

Persists document metadata, chunk references, and extracted financial
metrics for querying outside the vector store.

Why SQLite: Zero-config, portable, perfect for metadata queries.
No need for PostgreSQL when you're not running a multi-user service.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger(__name__)


class DocumentStore:
    """
    Persistent document metadata store using SQLite.

    Stores:
    - Document metadata (title, type, company, filing info)
    - Chunk references (chunk_id → document_id mapping)
    - Extracted financial metrics
    - Sentiment analysis results
    """

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or settings.paths.sqlite_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    document_type TEXT NOT NULL,
                    source_path TEXT,
                    company_name TEXT DEFAULT '',
                    ticker_symbol TEXT DEFAULT '',
                    filing_type TEXT DEFAULT '',
                    fiscal_period TEXT DEFAULT '',
                    word_count INTEGER DEFAULT 0,
                    chunk_count INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    metadata_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS financial_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    value REAL,
                    unit TEXT DEFAULT 'USD',
                    period TEXT DEFAULT '',
                    confidence REAL DEFAULT 0.0,
                    source_text TEXT DEFAULT '',
                    FOREIGN KEY (document_id) REFERENCES documents(document_id)
                );

                CREATE TABLE IF NOT EXISTS sentiment_results (
                    document_id TEXT PRIMARY KEY,
                    score REAL NOT NULL,
                    positive_count INTEGER DEFAULT 0,
                    negative_count INTEGER DEFAULT 0,
                    uncertainty_count INTEGER DEFAULT 0,
                    litigious_count INTEGER DEFAULT 0,
                    total_words INTEGER DEFAULT 0,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id)
                );

                CREATE INDEX IF NOT EXISTS idx_metrics_doc ON financial_metrics(document_id);
                CREATE INDEX IF NOT EXISTS idx_docs_ticker ON documents(ticker_symbol);
                CREATE INDEX IF NOT EXISTS idx_docs_type ON documents(filing_type);
            """)
        logger.info(f"Initialized document store: {self.db_path}")

    def _connect(self) -> sqlite3.Connection:
        """Create a database connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def add_document(
        self,
        document_id: str,
        title: str,
        document_type: str,
        source_path: str = "",
        company_name: str = "",
        ticker_symbol: str = "",
        filing_type: str = "",
        fiscal_period: str = "",
        word_count: int = 0,
        chunk_count: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a document record."""
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO documents
                   (document_id, title, document_type, source_path,
                    company_name, ticker_symbol, filing_type, fiscal_period,
                    word_count, chunk_count, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    document_id,
                    title,
                    document_type,
                    source_path,
                    company_name,
                    ticker_symbol,
                    filing_type,
                    fiscal_period,
                    word_count,
                    chunk_count,
                    json.dumps(metadata or {}),
                ),
            )

    def add_metrics(
        self,
        document_id: str,
        metrics: list[dict[str, Any]],
    ) -> None:
        """Insert financial metrics for a document."""
        with self._connect() as conn:
            conn.executemany(
                """INSERT INTO financial_metrics
                   (document_id, metric_name, value, unit, period, confidence, source_text)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        document_id,
                        m.get("metric_name", ""),
                        m.get("value"),
                        m.get("unit", "USD"),
                        m.get("period", ""),
                        m.get("confidence", 0.0),
                        m.get("source_text", ""),
                    )
                    for m in metrics
                ],
            )

    def add_sentiment(
        self,
        document_id: str,
        score: float,
        positive: int = 0,
        negative: int = 0,
        uncertainty: int = 0,
        litigious: int = 0,
        total_words: int = 0,
    ) -> None:
        """Insert sentiment analysis results."""
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO sentiment_results
                   (document_id, score, positive_count, negative_count,
                    uncertainty_count, litigious_count, total_words)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (document_id, score, positive, negative, uncertainty, litigious, total_words),
            )

    def get_document(self, document_id: str) -> dict | None:
        """Get a document by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_all_documents(self) -> list[dict]:
        """Get all documents."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_metrics(self, document_id: str) -> list[dict]:
        """Get financial metrics for a document."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM financial_metrics WHERE document_id = ?",
                (document_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_sentiment(self, document_id: str) -> dict | None:
        """Get sentiment for a document."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sentiment_results WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            return dict(row) if row else None

    def search_by_ticker(self, ticker: str) -> list[dict]:
        """Find all documents for a ticker symbol."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE ticker_symbol = ? ORDER BY created_at DESC",
                (ticker.upper(),),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, document_id: str) -> None:
        """Delete a document and all associated data."""
        with self._connect() as conn:
            conn.execute("DELETE FROM financial_metrics WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM sentiment_results WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    @property
    def document_count(self) -> int:
        """Total number of documents in the store."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) as cnt FROM documents").fetchone()
            return row["cnt"] if row else 0
