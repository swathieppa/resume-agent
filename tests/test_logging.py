import json
import logging

from app.core.logging import get_logger, request_id_var, setup_logging


def read_lines(capsys):
    out = capsys.readouterr().out.strip().splitlines()
    return [json.loads(line) for line in out]


def test_log_line_is_json_with_request_id(capsys):
    setup_logging("INFO")
    token = request_id_var.set("req-123")
    try:
        get_logger("test").info("hello", extra={"agent": "analyzer", "duration_ms": 42})
    finally:
        request_id_var.reset(token)

    (line,) = read_lines(capsys)
    assert line["event"] == "hello"
    assert line["level"] == "INFO"
    assert line["request_id"] == "req-123"
    assert line["agent"] == "analyzer"
    assert line["duration_ms"] == 42


def test_default_request_id_outside_a_request(capsys):
    setup_logging("INFO")
    get_logger("test").info("no request")
    (line,) = read_lines(capsys)
    assert line["request_id"] == "-"


def test_calling_setup_twice_does_not_duplicate_lines(capsys):
    setup_logging("INFO")
    setup_logging("INFO")
    get_logger("test").info("once")
    assert len(read_lines(capsys)) == 1


def test_exceptions_are_captured(capsys):
    setup_logging("INFO")
    try:
        raise ZeroDivisionError("boom")
    except ZeroDivisionError:
        get_logger("test").exception("boom")
    (line,) = read_lines(capsys)
    assert "ZeroDivisionError" in line["exception"]


def test_level_filtering(capsys):
    setup_logging("WARNING")
    get_logger("test").info("ignored")
    assert capsys.readouterr().out == ""
    logging.getLogger("test").warning("shown")
    assert len(read_lines(capsys)) == 1
