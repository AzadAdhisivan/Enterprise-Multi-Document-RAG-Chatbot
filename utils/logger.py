"""Centralized logging configuration."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

import config

_LOGGER: logging.Logger | None = None


def get_logger(name: str = "enterprise_rag") -> logging.Logger:
    """Return a configured logger writing to console and a rotating log file."""
    global _LOGGER
    if _LOGGER is not None:
        return logging.getLogger(name)

    config.ensure_directories()

    root_logger = logging.getLogger("enterprise_rag")
    root_logger.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
    root_logger.propagate = False

    if not root_logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        file_handler = RotatingFileHandler(
            config.LOG_FILE,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    _LOGGER = root_logger
    return logging.getLogger(name)
