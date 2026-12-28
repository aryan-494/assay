import json

import httpx
import pytest

from evalrag_ai.agent import runs
from evalrag_ai.agent.config import load_generation_settings
from evalrag_ai.agent.errors import RunPersistenceError
from evalrag_ai.agent.prompts import load_prompt
from evalrag_ai.providers.gemini_chat import GeminiChat
from evalrag_ai.providers.llm import LLMConfigError, LLMRequest
from evalrag_ai.retrieval.errors import InvalidQuery


def captured_body(request):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            content=(
                b'data: {"candidates":[{"content":{"parts":'
                b'[{"text":"{}"}]},"finishReason":"STOP"}],'
                b'"usageMetadata":{"promptTokenCount":1,'
                b'"candidatesTokenCount":1}}\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    chat = GeminiChat(
        "k", "m",
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    )
    list(chat.stream(request))
    return seen["body"]


def test_text_request_is_unchanged():
    body = captured_body(LLMRequest("s", "u"))

    assert "responseMimeType" not in body["generationConfig"]


def test_json_request_sets_mime_type_and_zero_temperature():
    body = captured_body(
        LLMRequest("s", "u", temperature=0.0, response_format="json")
    )

    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["temperature"] == 0.0


def test_invalid_response_format():
    with pytest.raises(LLMConfigError):
        LLMRequest("s", "u", response_format="xml")


def test_prompts_load_and_treat_input_as_data():
    for name in ("classify", "rewrite", "grade"):
        text = load_prompt(name)
        assert "untrusted" in text
        assert "JSON" in text

    with pytest.raises(ValueError):
        load_prompt("verify")



@pytest.mark.parametrize("value", [None, True, 1, [], {}])
def test_response_format_rejects_invalid_values(value):
    with pytest.raises(LLMConfigError):
        LLMRequest("s", "u", response_format=value)
