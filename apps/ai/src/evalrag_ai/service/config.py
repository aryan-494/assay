"""Service-only settings, with no secrets in configuration errors."""

from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from evalrag_ai.core.config import SettingsError, _ENV_FILES
from evalrag_ai.service.http import HttpOptions


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES, env_file_encoding="utf-8", extra="ignore",
        env_ignore_empty=True, case_sensitive=False,
    )

    internal_jwt_secret: SecretStr
    # Optional in this process; the Node signer also enforces separation.
    jwt_access_secret: SecretStr | None = None
    internal_jwt_issuer: str = "assay-api"
    internal_jwt_audience: str = "assay-ai"
    ai_query_capacity: int = Field(default=4, ge=1, le=32)
    ai_query_per_workspace: int = Field(default=2, ge=1, le=32)
    ai_retrieval_mode: Literal["hybrid", "vector", "fts"] = "hybrid"
    ai_retrieval_candidates: int = Field(default=50, ge=20, le=200)

    def to_http_options(self, *, deadline_seconds: float) -> HttpOptions:
        secret = self.internal_jwt_secret.get_secret_value()
        if (self.jwt_access_secret is not None
                and secret == self.jwt_access_secret.get_secret_value()):
            raise SettingsError("Internal JWT and access JWT secrets must be different.")
        try:
            if self.ai_query_per_workspace > self.ai_query_capacity:
                raise ValueError
            return HttpOptions(
                secret.encode("utf-8"), issuer=self.internal_jwt_issuer,
                audience=self.internal_jwt_audience, capacity=self.ai_query_capacity,
                per_workspace=self.ai_query_per_workspace, query_timeout=deadline_seconds,
            )
        except (ValueError, UnicodeError):
            raise SettingsError("Invalid internal service configuration.") from None


def load_service_settings() -> ServiceSettings:
    try:
        return ServiceSettings()
    except ValidationError:
        raise SettingsError("Invalid or missing internal service settings.") from None
