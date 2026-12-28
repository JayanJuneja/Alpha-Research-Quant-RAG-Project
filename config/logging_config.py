"""
Structured logging configuration using loguru.

Provides JSON-formatted logs for production and human-readable logs for development.
Every log entry includes correlation IDs for request tracing.
"""

import sys
import uuid
from contextvars import ContextVar
from typing import Any

from loguru import logger

from config.settings import settings

# Context variable for request correlation
correlation_id: ContextVar[str] = ContextVar("correlation_id", default="")


def get_correlation_id() -> str:
    """Get current correlation ID or generate a new one."""
    cid = correlation_id.get()
    if not cid:
        cid = uuid.uuid4().hex[:12]
        correlation_id.set(cid)
    return cid


def new_correlation_id() -> str:
    """Generate and set a new correlation ID."""
    cid = uuid.uuid4().hex[:12]
    correlation_id.set(cid)
    return cid


def json_formatter(record: dict[str, Any]) -> str:
    """Format log records as JSON for production."""
    import json

    log_entry = {
        "timestamp": record["time"].isoformat(),
        "level": record["level"].name,
        "message": record["message"],
        "module": record["module"],
        "function": record["function"],
        "line": record["line"],
        "correlation_id": get_correlation_id(),
    }

    if record.get("exception"):
        log_entry["exception"] = str(record["exception"])

    extra = record.get("extra", {})
    if extra:
        log_entry["extra"] = {
            k: v for k, v in extra.items() if k not in ("correlation_id", "json_line")
        }

    # loguru treats the returned string as a template, so hand it the finished line as a field
    record["extra"]["json_line"] = json.dumps(log_entry, default=str)
    return "{extra[json_line]}\n"


def text_formatter(record: dict[str, Any]) -> str:
    """Format log records as human-readable text for development."""
    cid = get_correlation_id()
    cid_str = f"[{cid}] " if cid else ""
    return (
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        f"{cid_str}"
        "<cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>\n"
    )


def setup_logging() -> None:
    """Configure logging based on settings."""
    logger.remove()

    fmt = json_formatter if settings.log_format == "json" else text_formatter

    logger.add(
        sys.stderr,
        format=fmt,
        level=settings.log_level,
        colorize=settings.log_format == "text",
    )

    logger.add(
        "logs/alpharesearch.log",
        format=json_formatter,
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="gz",
    )


def get_logger(name: str) -> logger:
    """Get a logger instance bound with module name."""
    return logger.bind(module_name=name)


# Initialize on import
setup_logging()
