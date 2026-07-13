"""
SolTwin v8.1.1 — Structured JSON Logging
Rotating file handler, UTC timestamps, component tagging.
"""

import json
import logging
import logging.handlers
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.config_loader import get_config


class JSONFormatter(logging.Formatter):
    """Emit log records as JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        log_obj: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if hasattr(record, "slot"):
            log_obj["slot"] = record.slot
        if hasattr(record, "epoch"):
            log_obj["epoch"] = record.epoch
        if hasattr(record, "component"):
            log_obj["component"] = record.component
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj, default=str)


def setup_logging(
    level: Optional[str] = None,
    log_file: Optional[Path] = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
) -> None:
    """Configure root logger with JSON rotating file + stderr."""
    cfg = get_config()
    level = level or cfg.logging.level
    log_file = log_file or cfg.logging.file

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Clear existing handlers
    for handler in root.handlers[:]:
        root.removeHandler(handler)

    # stderr handler
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(JSONFormatter())
    root.addHandler(stderr_handler)

    # File handler (rotating)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count
        )
        file_handler.setFormatter(JSONFormatter())
        root.addHandler(file_handler)

    logging.info("Logging initialized", extra={"component": "logging"})