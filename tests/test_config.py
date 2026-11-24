import pytest
from pydantic import ValidationError

from app.config import Settings


def make(**overrides):
    """Build Settings from explicit values, ignoring the real .env file."""
    base = {"gemini_api_key": "fake-gemini", "api_keys": "key-one, key-two"}
    base.update(overrides)
    return Settings(_env_file=None, **base)


def test_defaults_are_applied():
    s = make()
    assert s.gemini_model == "gemini-3.5-flash"
    assert s.llm_timeout_seconds == 25
    assert s.log_level == "INFO"


def test_api_keys_split_and_trimmed():
    assert make().api_key_list == ["key-one", "key-two"]


def test_secrets_are_masked_when_printed():
    s = make()
    assert "fake-gemini" not in repr(s)
    assert "key-one" not in str(s)


def test_log_level_is_case_insensitive():
    assert make(log_level="debug").log_level == "DEBUG"


def test_invalid_log_level_rejected():
    with pytest.raises(ValidationError):
        make(log_level="LOUD")


def test_empty_api_keys_rejected():
    with pytest.raises(ValidationError):
        make(api_keys=" , ")


def test_timeout_out_of_range_rejected():
    with pytest.raises(ValidationError):
        make(llm_timeout_seconds=1)
