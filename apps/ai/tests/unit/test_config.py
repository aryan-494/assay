import pytest

from evalrag_ai.core.config import SettingsError, load_settings

ENV = ["DATABASE_URL_WORKER", "S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY", "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "S3_ENDPOINT", "S3_FORCE_PATH_STYLE"]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)


def test_missing_variables_named_without_values(monkeypatch):
    monkeypatch.setenv("S3_SECRET_KEY", "super-secret-should-not-print")
    with pytest.raises(SettingsError) as e:
        load_settings(_env_file=None)
    msg = str(e.value)
    for name in ("DATABASE_URL_WORKER", "S3_BUCKET", "S3_ACCESS_KEY", "EMBEDDING_PROVIDER", "EMBEDDING_MODEL"):
        assert name in msg
    assert "super-secret-should-not-print" not in msg


def test_invalid_value_error_does_not_echo_it(monkeypatch):
    for k, v in dict(DATABASE_URL_WORKER="postgresql://u:pw@h/d", S3_BUCKET="b", S3_ACCESS_KEY="a", S3_SECRET_KEY="s", EMBEDDING_PROVIDER="fake", EMBEDDING_MODEL="m").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("S3_FORCE_PATH_STYLE", "maybe-secret")
    with pytest.raises(SettingsError) as e:
        load_settings(_env_file=None)
    assert "S3_FORCE_PATH_STYLE" in str(e.value) and "maybe-secret" not in str(e.value)


def test_secrets_not_in_repr_and_path_style_default(monkeypatch):
    for k, v in dict(DATABASE_URL_WORKER="postgresql://u:pw@h/d", S3_BUCKET="b", S3_ACCESS_KEY="a", S3_SECRET_KEY="topsecret", EMBEDDING_PROVIDER="fake", EMBEDDING_MODEL="m", S3_ENDPOINT="http://localhost:9000").items():
        monkeypatch.setenv(k, v)
    s = load_settings(_env_file=None)
    assert "topsecret" not in repr(s) and "pw@" not in repr(s)
    assert s.force_path_style is True
