import pytest

from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMConfigError,
    LLMDone,
    LLMRequest,
    MAX_SYSTEM_CHARS,
    MAX_USER_CHARS,
)


def test_request_does_not_expose_prompt_in_repr():
    request = LLMRequest(
        "private-system-instructions",
        "confidential-workspace-content",
    )

    assert request.system == "private-system-instructions"
    assert request.user == "confidential-workspace-content"

    assert "private-system-instructions" not in repr(request)
    assert "confidential-workspace-content" not in repr(request)


@pytest.mark.parametrize("field", ["system", "user"])
@pytest.mark.parametrize("value", [
    "",
    "   ",
    None,
    77,
    "a" + chr(0) + "b",
])
def test_invalid_prompt_text(field, value):
    fields = {
        "system": "rules",
        "user": "question",
    }

    fields[field] = value

    with pytest.raises(LLMConfigError):
        LLMRequest(**fields)


@pytest.mark.parametrize("field,limit", [
    ("system", MAX_SYSTEM_CHARS),
    ("user", MAX_USER_CHARS),
])
def test_prompt_size_limits(field, limit):
    fields = {
        "system": "rules",
        "user": "question",
    }

    fields[field] = "x" * (limit + 1)

    with pytest.raises(LLMConfigError):
        LLMRequest(**fields)


@pytest.mark.parametrize("value", [
    True,
    15,
    8193,
    32.0,
    "32",
    None,
])
def test_invalid_output_token_limit(value):
    with pytest.raises(LLMConfigError):
        LLMRequest("rules", "question", max_output_tokens=value)


@pytest.mark.parametrize("value", [
    True,
    -0.1,
    1.1,
    float("nan"),
    float("inf"),
    float("-inf"),
    "0.5",
    None,
    10**400,
])
def test_invalid_temperature(value):
    with pytest.raises(LLMConfigError):
        LLMRequest("rules", "question", temperature=value)


@pytest.mark.parametrize("value", [
    True,
    "1",
    float("nan"),
    float("inf"),
    float("-inf"),
    10**400,
])
def test_invalid_deadline(value):
    with pytest.raises(LLMConfigError):
        LLMRequest("rules", "question", deadline=value)


def test_valid_request_boundaries():
    low = LLMRequest(
        "rules", "question",
        max_output_tokens=16,
        temperature=0,
        deadline=0.0,
    )

    high = LLMRequest(
        "rules", "question",
        max_output_tokens=8192,
        temperature=1,
    )

    assert low.max_output_tokens == 16
    assert high.max_output_tokens == 8192


@pytest.mark.parametrize("done", [
    LLMDone(None, None, "stop"),
    LLMDone(100, 20, "length"),
])
def test_valid_terminal_metadata(done):
    assert done.finish_reason in ("stop", "length")


@pytest.mark.parametrize("field", [
    "input_tokens",
    "output_tokens",
])
@pytest.mark.parametrize("value", [
    True,
    -1,
    2**31,
    1.0,
    "4",
])
def test_invalid_provider_usage(field, value):
    fields = {
        "input_tokens": 10,
        "output_tokens": 5,
        "finish_reason": "stop",
    }

    fields[field] = value

    with pytest.raises(LLMBadResponse):
        LLMDone(**fields)


@pytest.mark.parametrize("reason", [
    "",
    "OTHER",
    "STOP",
    None,
    [],
])
def test_invalid_terminal_reason(reason):
    with pytest.raises(LLMBadResponse):
        LLMDone(10, 20, reason)
