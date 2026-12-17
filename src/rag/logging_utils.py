"""Structured single-line UTF-8 JSON logging utilities for the RAG pipeline."""

import json
import logging
from datetime import datetime, timezone
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format Python log records as single-line UTF-8 JSON strings.

    Emits a UTC ISO-8601 timestamp, level, logger name, and message, and merges
    any structured metadata passed via ``extra={"fields": {...}}``.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record into a single-line JSON string."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "fields", None)
        if isinstance(extra_fields, dict):
            for key, value in extra_fields.items():
                if key not in payload:
                    payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger configured with JsonFormatter without adding duplicate handlers.

    Reuses any existing JSON-formatted handler on the named logger so repeated calls
    across modules never emit duplicate log lines.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not any(isinstance(handler.formatter, JsonFormatter) for handler in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(JsonFormatter())
        logger.addHandler(stream_handler)
    logger.propagate = False
    return logger
