"""Worker settings, read from the environment (and .env files).

The same variable names the Node API uses are reused (S3_*, EMBEDDING_*), so one .env feeds both services.
Priority, highest first: real environment, apps/ai/.env, apps/api/.env, repo-root .env.
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_AI_DIR = Path(__file__).resolve().parents[3]  # apps/ai
_ENV_FILES = (  # later files win
    _AI_DIR.parents[1] / ".env",
    _AI_DIR.parent / "api" / ".env",
    _AI_DIR / ".env",
)

EMBEDDING_DIM = 768  # the database only accepts vector(768) (index_configs.embedding_dim CHECK)


class SettingsError(Exception):
    """Configuration is missing or invalid. The message names variables, never values."""


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES, env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True, case_sensitive=False
    )

    # Database: the worker connects as the evalrag_worker role (not the app, not the owner).
    database_url_worker: SecretStr

    # Object storage: same names as the Node API.
    s3_endpoint: str | None = None
    s3_region: str = "us-east-1"
    s3_bucket: str
    s3_access_key: SecretStr
    s3_secret_key: SecretStr
    s3_force_path_style: bool | None = None  # defaults to True when an endpoint (MinIO) is set

    # Embeddings: same names as the Node API; the index recipe in the database must agree with them.
    embedding_provider: str
    embedding_model: str
    gemini_api_key: Annotated[SecretStr | None, Field(validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"))] = None
    embed_batch_size: int = Field(default=50, ge=1, le=100)

    # Worker behaviour
    worker_poll_interval_seconds: float = Field(default=2.0, gt=0)
    heartbeat_interval_seconds: float = Field(default=10.0, gt=0)
    worker_id: str | None = None

    # Reliability (Day 6)
    retry_base_seconds: float = Field(default=5.0, gt=0)      # first retry waits about this long, then doubles
    retry_max_seconds: float = Field(default=900.0, gt=0)     # backoff never exceeds this
    stale_job_seconds: float = Field(default=60.0, gt=0)      # no heartbeat for this long = the worker is gone
    reaper_interval_seconds: float = Field(default=30.0, gt=0)
    reaper_batch_size: int = Field(default=20, ge=1)
    shutdown_grace_seconds: float = Field(default=30.0, ge=0)  # after SIGTERM, how long the current job may keep running

    # Parsing guards
    parse_max_pages: int = Field(default=500, ge=1)
    parse_timeout_seconds: float = Field(default=60.0, gt=0)
    parse_max_chars: int = Field(default=5_000_000, ge=1000)

    @model_validator(mode="after")
    def _heartbeat_vs_stale(self) -> "WorkerSettings":
        # A job must survive two missed heartbeats before it is called stale, or healthy jobs would be stolen.
        if self.stale_job_seconds < 3 * self.heartbeat_interval_seconds:
            raise ValueError("STALE_JOB_SECONDS must be at least 3 x HEARTBEAT_INTERVAL_SECONDS")
        return self

    @property
    def force_path_style(self) -> bool:
        return self.s3_force_path_style if self.s3_force_path_style is not None else self.s3_endpoint is not None


def load_settings(**overrides: object) -> WorkerSettings:
    """Load settings; on error raise SettingsError naming the variables only (pydantic would print the values)."""
    try:
        return WorkerSettings(**overrides)  # type: ignore[arg-type]
    except ValidationError as exc:
        lines = []
        for err in exc.errors(include_input=False, include_url=False):
            name = ".".join(str(p) for p in err["loc"]).upper() or "SETTINGS"
            lines.append(f"  - {name}: {err['msg']}")
        raise SettingsError("Invalid worker configuration:\n" + "\n".join(lines)) from None
