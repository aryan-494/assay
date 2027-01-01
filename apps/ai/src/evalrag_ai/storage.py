"""S3-compatible object storage (AWS S3, MinIO). Same S3_* variables as the Node API."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import boto3
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError

from evalrag_ai.core.config import WorkerSettings
from evalrag_ai.ingestion.errors import StorageError


@dataclass(frozen=True, slots=True)
class S3Settings:
    bucket: str
    access_key: str
    secret_key: str
    region: str = "us-east-1"
    endpoint: str | None = None
    force_path_style: bool = False

    @classmethod
    def from_worker(cls, s: WorkerSettings) -> "S3Settings":
        return cls(s.s3_bucket, s.s3_access_key.get_secret_value(), s.s3_secret_key.get_secret_value(), s.s3_region, s.s3_endpoint, s.force_path_style)


_TRANSIENT_CODES = {"RequestTimeout", "RequestTimeTooSkewed", "SlowDown", "Throttling", "ThrottlingException", "InternalError", "ServiceUnavailable", "RequestLimitExceeded"}


def _transient(exc: ClientError) -> bool:
    """Server-side and throttling errors may clear up; 4xx errors such as AccessDenied will not."""
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
    return status >= 500 or status == 429 or exc.response.get("Error", {}).get("Code", "") in _TRANSIENT_CODES


class ObjectStore:
    def __init__(self, cfg: S3Settings) -> None:
        self.bucket = cfg.bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=cfg.endpoint,
            region_name=cfg.region,
            aws_access_key_id=cfg.access_key,
            aws_secret_access_key=cfg.secret_key,
            config=Config(
                s3={"addressing_style": "path" if cfg.force_path_style else "auto"},
                # Only send/verify checksums when the API requires it: S3-compatible servers often reject the new defaults.
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                retries={"max_attempts": 3, "mode": "standard"},
                connect_timeout=10,
                read_timeout=60,
            ),
        )

    def get_bytes(self, key: str, *, expected_size: int, expected_sha256: bytes | None = None) -> bytes:
        """Download one object, refusing anything larger than the database says, and verify its SHA-256."""
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=key)
            body = resp["Body"].read(expected_size + 1)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404", "NotFound"):
                raise StorageError("The original file is missing from object storage.") from None
            raise StorageError(f"Object storage returned an error ({code or 'unknown'}).", retryable=_transient(exc)) from None
        except BotoCoreError as exc:
            raise StorageError(f"Could not reach object storage ({type(exc).__name__}).", retryable=True) from None
        if len(body) != expected_size:
            raise StorageError(f"The stored file size ({len(body)}{'+' if len(body) > expected_size else ''} bytes) does not match the database ({expected_size}).")
        if expected_sha256 is not None and hashlib.sha256(body).digest() != expected_sha256:
            raise StorageError("The stored file does not match its recorded SHA-256 (corrupted or wrong object).")
        return body

    def get_bytes_bounded(self, key: str, *, max_bytes: int) -> bytes:
        """Download one object of unknown size, refusing anything larger than `max_bytes` (used for derived objects such as parsed text)."""
        try:
            body = self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read(max_bytes + 1)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404", "NotFound"):
                raise StorageError("The parsed document text is missing from object storage.") from None
            raise StorageError(f"Object storage returned an error ({code or 'unknown'}).", retryable=_transient(exc)) from None
        except BotoCoreError as exc:
            raise StorageError(f"Could not reach object storage ({type(exc).__name__}).", retryable=True) from None
        if len(body) > max_bytes:
            raise StorageError("The stored object is larger than the allowed maximum.")
        return body

    def put_bytes(self, key: str, data: bytes, content_type: str) -> None:
        try:
            self._client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        except ClientError as exc:
            raise StorageError(f"Object storage rejected the write ({exc.response.get('Error', {}).get('Code', 'unknown')}).", retryable=_transient(exc)) from None
        except BotoCoreError as exc:
            raise StorageError(f"Could not reach object storage ({type(exc).__name__}).", retryable=True) from None
