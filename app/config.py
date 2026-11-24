"""Application settings, loaded from environment variables / the .env file.

Why a Settings class instead of os.getenv()?
  * Values are typed (an int is an int, not the string "60").
  * Bad or missing values stop the app at startup with a clear error.
  * Secrets are wrapped in SecretStr so they never print by accident.
"""
from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the project root (the folder containing .env), so the app
# finds its config no matter which directory you launch it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables in the environment
    )

    # Every field carries a `description`: it is the single source of truth for the README's configuration
    # table (tests/test_docs.py fails if the README and this class disagree).

    # --- LLM providers ---
    gemini_api_key: SecretStr = Field(..., description="Gemini API key (free tier works). Required.")
    gemini_model: str = Field(default="gemini-3.5-flash", description="Primary LLM model name. Providers retire models, so keep it configurable.")
    ollama_model: str = Field(default="qwen2.5:14b", description="Fallback model served by Ollama.")
    ollama_host: str = Field(default="http://localhost:11434", description="Where Ollama listens.")

    # --- API security ---
    # Stored as one comma-separated string; use the `api_key_list` property.
    api_keys: SecretStr = Field(..., description="Comma-separated API keys clients may send in X-API-Key. Required. Rotate by adding the new key, then removing the old one.")

    # --- App behavior ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO", description="Log verbosity. Case-insensitive.")
    llm_timeout_seconds: int = Field(default=25, ge=5, le=300, description="Per-call LLM timeout in seconds (the Writer gets 2x). A timed-out call is not retried; the fallback provider takes over.")
    max_profile_chars: int = Field(default=20000, ge=500, le=200000, description="Maximum size of a request's JSON in characters. Larger requests get 413.")
    max_body_bytes: int = Field(default=262144, ge=1000, le=10_000_000, description="Hard cap on the HTTP body in bytes, enforced before the body is read into memory.")
    max_concurrent_requests: int = Field(default=4, ge=1, le=100, description="Resume pipelines allowed to run at once. Beyond this the API answers 503 server_busy immediately (no queueing). Keep it below ~40 (the worker-thread pool) and within what your LLM can serve.")
    metrics_require_auth: bool = Field(default=True, description="Require an API key to read /metrics (X-API-Key or Authorization: Bearer).")
    rate_limit_enabled: bool = Field(default=True, description="Per-API-key rate limiting (token bucket).")
    rate_limit_per_minute: int = Field(default=10, ge=1, le=6000, description="Sustained requests per minute per API key.")
    rate_limit_burst: int = Field(default=5, ge=1, le=1000, description="Requests a key may send at once before being limited.")
    circuit_failure_threshold: int = Field(default=2, ge=1, le=10, description="Consecutive failures that trip an LLM provider's circuit breaker.")
    circuit_recovery_seconds: int = Field(default=60, ge=5, le=3600, description="Seconds a tripped circuit stays open before one probe call is allowed.")
    request_deadline_seconds: int = Field(default=180, ge=30, le=900, description="Total time budget for one resume request. Checked between stages, so the worst case is the budget plus one in-flight LLM call.")
    log_dir: str = Field(default="", description="Empty = log to stdout only (right for containers). Otherwise a folder, relative to the project root, for a rotating app.log.")
    enable_docs: bool = Field(default=True, description="Serve the interactive API docs at /docs and /openapi.json. The Docker setup turns this off by default.")

    @field_validator("log_level", mode="before")
    @classmethod
    def _uppercase_log_level(cls, v: str) -> str:
        # Accept "info" as well as "INFO".
        return v.upper() if isinstance(v, str) else v

    @field_validator("api_keys")
    @classmethod
    def _require_at_least_one_key(cls, v: SecretStr) -> SecretStr:
        keys = [k.strip() for k in v.get_secret_value().split(",") if k.strip()]
        if not keys:
            raise ValueError("API_KEYS must contain at least one non-empty key")
        return v

    @property
    def api_key_list(self) -> List[str]:
        """The configured client API keys as a clean list."""
        return [k.strip() for k in self.api_keys.get_secret_value().split(",") if k.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return the one shared Settings instance (created on first use)."""
    return Settings()
