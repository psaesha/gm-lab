"""Layer 2: logging carries the run id; the file gets tracebacks and the console does not."""

import io
import logging
from pathlib import Path

from gm_lab.core.logging_setup import bind_run_id, log_to_file, setup_logging


def test_every_record_inside_bind_run_id_carries_the_id(tmp_path: Path) -> None:
    console = io.StringIO()
    setup_logging(logging.INFO, stream=console)
    log = logging.getLogger("gm_lab.test")
    with bind_run_id("sweep-abc"):
        log.info("inside")
    log.info("outside")
    lines = console.getvalue().splitlines()
    assert "run=sweep-abc" in lines[0] and "inside" in lines[0]
    assert "run=-" in lines[1]


def test_the_file_gets_the_traceback_and_the_console_does_not(tmp_path: Path) -> None:
    console = io.StringIO()
    setup_logging(logging.INFO, stream=console)
    log = logging.getLogger("gm_lab.test")
    path = tmp_path / "run.log"
    with bind_run_id("cell-1"), log_to_file(path):
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            log.exception("cell failed")
    log.info("after the file closed")
    file_text = path.read_text()
    assert "Traceback" in file_text and "RuntimeError: boom" in file_text
    assert "run=cell-1" in file_text and "after the file closed" not in file_text
    assert "Traceback" not in console.getvalue()
    assert "cell failed" in console.getvalue()


def test_setup_twice_does_not_double_lines() -> None:
    console = io.StringIO()
    setup_logging(logging.INFO, stream=console)
    setup_logging(logging.INFO, stream=console)
    logging.getLogger("gm_lab.test").info("once")
    assert console.getvalue().count("once") == 1
