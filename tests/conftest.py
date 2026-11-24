"""Shared test fixtures (pytest loads this file automatically)."""
import logging

import pytest


@pytest.fixture(autouse=True)
def fresh_metrics():
    """Every test starts with zeroed metrics, so counters never leak between tests."""
    from app.core.metrics import Metrics, set_metrics

    set_metrics(Metrics())


@pytest.fixture(autouse=True)
def restore_logging():
    """setup_logging() replaces the root logger's handlers. Put them back after every
    test so one test's log handler (pointing at a captured stream) never leaks into the next."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
