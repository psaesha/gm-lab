"""
Logging setup
-------------
Configured once, by each experiment's main(). Modules log with logging.getLogger(__name__).

- setup_logging(level): one console handler on the root logger. Console lines are one line
  each, with no traceback (a person reads a plain sentence; the traceback goes to the file).
  Calling it again replaces the handler rather than adding a second.
- bind_run_id(run_id): inside the with-block, every log record carries run_id (shown as
  "run=<id>"; "run=-" outside any run).
- log_to_file(path): inside the with-block, records also go to path, with full tracebacks.
"""

import contextlib
import logging
import sys
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import TextIO, override

_run_id: ContextVar[str] = ContextVar("gm_lab_run_id", default="-")
_CONSOLE_FORMAT = "%(asctime)s %(levelname)s %(name)s run=%(run_id)s %(message)s"
_FILE_FORMAT = "%(asctime)s %(levelname)s %(name)s run=%(run_id)s %(message)s"


class _RunIdFilter(logging.Filter):
    @override
    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _run_id.get()
        return True


class _OneLineFormatter(logging.Formatter):
    """Drops tracebacks so console errors stay one plain line."""

    @override
    def format(self, record: logging.LogRecord) -> str:
        saved = record.exc_info, record.exc_text, record.stack_info
        record.exc_info, record.exc_text, record.stack_info = None, None, None
        try:
            return super().format(record)
        finally:
            record.exc_info, record.exc_text, record.stack_info = saved


class _ConsoleHandler(logging.StreamHandler[TextIO]):
    """Marks the handler setup_logging owns, so a second call replaces it."""


def setup_logging(level: int = logging.INFO, stream: TextIO | None = None) -> None:
    """Send log records at level and above to the console, one line each."""
    root = logging.getLogger()
    for handler in [h for h in root.handlers if isinstance(h, _ConsoleHandler)]:
        root.removeHandler(handler)
    handler = _ConsoleHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(_OneLineFormatter(_CONSOLE_FORMAT))
    handler.addFilter(_RunIdFilter())
    root.addHandler(handler)
    root.setLevel(level)


@contextlib.contextmanager
def bind_run_id(run_id: str) -> Iterator[None]:
    """Stamp run_id on every log record made inside the with-block."""
    token = _run_id.set(run_id)
    try:
        yield
    finally:
        _run_id.reset(token)


@contextlib.contextmanager
def log_to_file(path: Path) -> Iterator[None]:
    """Also write every log record to path (with tracebacks) inside the with-block."""
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FILE_FORMAT))
    handler.addFilter(_RunIdFilter())
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()
