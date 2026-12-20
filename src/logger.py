"""
src/logger.py — structlog JSON logging configuration.

Call configure_logging() exactly once at application startup (in FastAPI lifespan).
All modules obtain a logger via:

    import structlog
    log = structlog.get_logger(__name__)

Design Document Reference: Section 4 (Component Breakdown), Phase 5 (Observability)
"""
from __future__ import annotations

import logging
import sys

import structlog


class _NamedPrintLogger(structlog.PrintLogger):
    """PrintLogger that remembers the name passed to ``structlog.get_logger(__name__)``."""

    def __init__(self, name: str | None = None, file=None) -> None:
        super().__init__(file=file)
        self.name = name


def _named_logger_factory(*args):
    return _NamedPrintLogger(args[0] if args else None, sys.stdout)


def _add_logger_name(logger, method_name, event_dict):
    """Inject the originating module name (e.g. ``src.hitl``) as the ``logger`` key."""
    event_dict["logger"] = getattr(logger, "name", None) or "app"
    return event_dict


def configure_logging(log_level: str = "INFO") -> None:
    """
    Configure structlog for structured JSON output to stdout.

    Processors applied in order:
    0. merge_contextvars   — adds request_id (and anything bound per request)
    1. add_log_level       — adds "level" key
    2. _add_logger_name    — adds "logger" key (PrintLogger-safe)
    3. TimeStamper         — adds ISO-8601 "timestamp" key
    4. StackInfoRenderer   — renders stack_info if present
    5. format_exc_info     — renders exception info if present
    6. UnicodeDecoder      — ensures all strings are unicode
    7. JSONRenderer        — serialises the entire event dict to JSON
    """
    processors: list = [
        structlog.contextvars.merge_contextvars,  # request_id etc., bound per request
        structlog.stdlib.add_log_level,
        _add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper(), logging.INFO)
        ),
        logger_factory=_named_logger_factory,
        cache_logger_on_first_use=True,
    )


# Module-level logger — usable before configure_logging() is called.
log = structlog.get_logger(__name__)
