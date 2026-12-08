"""Offline behavior of the role-routed chat completion client."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import deque
from copy import deepcopy
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest
from pydantic import BaseModel, ValidationError

from bookalpha.config import LLMConfig, load_llm_config
from bookalpha.utils.llm import (
    LLMInvocationError,
    RoleLLMClient,
    StructuredOutputError,
    ToolSpec,
    create_llm_client,
    extract_json_payload,
)

SYSTEM_PROMPT = "You are a research assistant."
USER_PROMPT = "Summarize today's results."


class FakeClient:
    def __init__(self, *outcomes: SimpleNamespace | dict[str, Any] | BaseException) -> None:
        self.chat = SimpleNamespace(completions=self)
        self.calls: list[dict[str, Any]] = []
        self.outcomes = deque(outcomes)

    def create(self, **kwargs: Any) -> SimpleNamespace | dict[str, Any]:
        self.calls.append(deepcopy(kwargs))
        outcome = self.outcomes.popleft()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class Summary(BaseModel):
    title: str
    count: int


class ToolResult(BaseModel):
    session: date
    label: str


def test_factory_routes_opt_in_without_reading_api_credentials(
    llm_config: LLMConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tenacity")
    from bookalpha.utils import codex_completion

    # Verify selection independently from the app-server protocol tests.
    fake = Mock(return_value={"choices": [{"message": {"content": "codex-only"}}]})
    constructor = Mock(return_value=fake)
    monkeypatch.setattr(codex_completion, "CodexCompletion", constructor)
    monkeypatch.delenv(llm_config.provider.api_key_env, raising=False)
    with pytest.raises(ValueError, match=llm_config.provider.api_key_env):
        create_llm_client(llm_config, role="researcher")
    llm_config.provider.protocol = "codex_oauth"
    client = create_llm_client(llm_config, role="researcher")
    assert client.complete_text(system_prompt="system", user_prompt="user") == "codex-only"
    role = llm_config.roles.researcher
    constructor.assert_called_once_with(role.model, role.timeout_seconds)


@pytest.fixture
def llm_config(repo_root: Path) -> LLMConfig:
    return load_llm_config(repo_root / "configs" / "llm.yaml")


def _role_client(
    config: LLMConfig,
    fake: FakeClient,
    *,
    max_retries: int = 2,
) -> RoleLLMClient:
    pytest.importorskip("tenacity")
    return RoleLLMClient(
        role="researcher",
        role_config=config.roles.researcher.model_copy(update={"max_retries": max_retries}),
        client=fake,
        retry_min_wait=0.0,
        retry_max_wait=0.0,
    )


def _response(
    content: str | None = None,
    *tool_calls: SimpleNamespace,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _tool_call(call_id: str, name: str, arguments: str = "{}") -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def test_import_leaves_optional_dependencies_unloaded(repo_root: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import bookalpha.utils.llm

optional = {"openai", "tenacity", "httpx", "langgraph", "langchain_core"}
loaded = optional & {name.partition(".")[0] for name in sys.modules}
assert not loaded, sorted(loaded)
""",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("api_key", [None, "", "  \t"])
def test_factory_requires_configured_api_key(
    llm_config: LLMConfig, monkeypatch: pytest.MonkeyPatch, api_key: str | None
) -> None:
    key_env = llm_config.provider.api_key_env
    monkeypatch.delenv(key_env, raising=False)
    if api_key is not None:
        monkeypatch.setenv(key_env, api_key)

    with pytest.raises(ValueError, match=key_env):
        create_llm_client(llm_config, role="researcher")


def test_factory_lists_all_supported_roles(llm_config: LLMConfig) -> None:
    with pytest.raises(ValueError, match="missing_role") as exc_info:
        create_llm_client(llm_config, role="missing_role")

    assert all(role in str(exc_info.value) for role in type(llm_config.roles).model_fields)


def test_factory_routes_roles_and_bypasses_sdk_for_injected_client(
    llm_config: LLMConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    openai = pytest.importorskip("openai")
    pytest.importorskip("tenacity")

    monkeypatch.delenv(llm_config.provider.api_key_env, raising=False)
    sdk_constructor = Mock(side_effect=AssertionError("An injected client is already available"))
    monkeypatch.setattr(openai, "OpenAI", sdk_constructor)
    callback = Mock()
    for role in type(llm_config.roles).model_fields:
        fake = FakeClient(_response("answer"))
        client = create_llm_client(llm_config, role=role, client=fake, on_usage=callback)
        role_config = getattr(llm_config.roles, role)
        assert client.role == role
        assert client.role_config is role_config
        assert client.model == role_config.model
        assert client.on_usage is callback
        assert (
            client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT) == "answer"
        )
        assert fake.calls == [
            {
                "model": role_config.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT},
                ],
                "temperature": role_config.temperature,
                "max_tokens": role_config.max_tokens,
            }
        ]

    sdk_constructor.assert_not_called()


@pytest.mark.parametrize("base_url", [" https://llm.example.test/v1 \t", "  ", "", None])
def test_factory_configures_sdk_without_sdk_retries(
    llm_config: LLMConfig, monkeypatch: pytest.MonkeyPatch, base_url: str | None
) -> None:
    openai = pytest.importorskip("openai")
    pytest.importorskip("tenacity")

    sdk_constructor = Mock(return_value=FakeClient(_response("answer")))
    monkeypatch.setattr(openai, "OpenAI", sdk_constructor)
    monkeypatch.setenv(llm_config.provider.api_key_env, " offline-key \t")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example.test/v1")
    base_env = llm_config.provider.base_url_env
    if base_url is None:
        monkeypatch.delenv(base_env, raising=False)
    else:
        monkeypatch.setenv(base_env, base_url)

    client = create_llm_client(llm_config, role="critic")

    sdk_constructor.assert_called_once_with(
        api_key="offline-key",
        base_url=(base_url or "").strip() or "https://api.openai.com/v1",
        timeout=llm_config.roles.critic.timeout_seconds,
        max_retries=0,
    )
    assert client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT) == "answer"


@pytest.mark.parametrize(
    "error",
    [TimeoutError(), ConnectionError(), StatusError(408), StatusError(429), StatusError(502)],
)
def test_transient_errors_retry_and_report_usage(llm_config: LLMConfig, error: Exception) -> None:
    fake = FakeClient(
        error,
        ConnectionError("temporary connection failure"),
        _response("answer", usage=SimpleNamespace(prompt_tokens=17, completion_tokens=8)),
    )
    client = _role_client(llm_config, fake)
    callback = Mock()
    client.set_usage_callback(callback)

    assert client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT) == "answer"

    assert len(fake.calls) == 3
    assert fake.calls[0] == fake.calls[1] == fake.calls[2]
    callback.assert_called_once_with(
        role="researcher", model=client.model, input_tokens=17, output_tokens=8, retries=2
    )


@pytest.mark.parametrize("sdk_error", ["APITimeoutError", "APIConnectionError"])
def test_sdk_connection_errors_retry(llm_config: LLMConfig, sdk_error: str) -> None:
    import httpx

    openai = pytest.importorskip("openai")

    error = getattr(openai, sdk_error)(request=httpx.Request("POST", "https://llm.example.test"))
    fake = FakeClient(error, _response("answer"))
    client = _role_client(llm_config, fake, max_retries=1)

    assert client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT) == "answer"
    assert len(fake.calls) == 2


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit()])
def test_interrupted_retry_reports_usage_and_propagates(
    llm_config: LLMConfig, error: BaseException
) -> None:
    fake = FakeClient(TimeoutError(), error, _response("unused"))
    client = _role_client(llm_config, fake)
    callback = Mock()
    client.set_usage_callback(callback)

    with pytest.raises(type(error)) as exc_info:
        client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT)

    assert exc_info.value is error
    assert len(fake.calls) == 2
    callback.assert_called_once_with(
        role="researcher", model=client.model, input_tokens=0, output_tokens=0, retries=1
    )


@pytest.mark.parametrize(
    "error",
    [
        StatusError(400),
        StatusError(401),
        StatusError(403),
        StatusError(404),
        ValueError(),
        NotImplementedError(),
    ],
)
def test_non_transient_errors_propagate_without_retry(
    llm_config: LLMConfig, error: Exception
) -> None:
    fake = FakeClient(error, _response("unused"))
    client = _role_client(llm_config, fake)
    callback = Mock()
    client.set_usage_callback(callback)

    with pytest.raises(type(error)) as exc_info:
        client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT)

    assert exc_info.value is error
    assert len(fake.calls) == 1
    callback.assert_called_once_with(
        role="researcher", model=client.model, input_tokens=0, output_tokens=0, retries=0
    )


@pytest.mark.parametrize("max_retries", [-1, 0, 2])
def test_exhausted_retries_chain_the_last_error_and_report_usage(
    llm_config: LLMConfig, max_retries: int
) -> None:
    retries = max(0, max_retries)
    last_error = StatusError(503)
    failures = [TimeoutError() for _ in range(retries)]
    fake = FakeClient(*failures, last_error, _response("unused"))
    client = _role_client(llm_config, fake, max_retries=max_retries)
    callback = Mock()
    client.set_usage_callback(callback)

    with pytest.raises(LLMInvocationError, match="HTTP 503") as exc_info:
        client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT)

    assert exc_info.value.__cause__ is last_error
    assert len(fake.calls) == retries + 1
    callback.assert_called_once_with(
        role="researcher", model=client.model, input_tokens=0, output_tokens=0, retries=retries
    )


def test_usage_accepts_alternate_token_fields_and_callback_can_be_cleared(
    llm_config: LLMConfig,
) -> None:
    fake = FakeClient(
        {
            "choices": [{"message": {"content": "  first answer\n"}}],
            "usage": {"prompt_tokens": None, "input_tokens": 10, "output_tokens": 4},
        },
        _response("second answer"),
    )
    client = _role_client(llm_config, fake)
    callback = Mock()
    client.set_usage_callback(callback)

    first = client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT)
    client.set_usage_callback(None)
    second = client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT)

    assert (first, second) == ("  first answer\n", "second answer")
    callback.assert_called_once_with(
        role="researcher", model=client.model, input_tokens=10, output_tokens=4, retries=0
    )


def test_tool_loop_executes_multiple_calls_and_serializes_outputs(llm_config: LLMConfig) -> None:
    parameters = {"type": "object", "properties": {"kind": {"type": "string"}}}
    result = ToolResult(session=date(2026, 1, 2), label="研究")
    handler = Mock(side_effect=[result, [result], {"total": 2}, "完成"])
    tool = ToolSpec("lookup", "Look up a session", parameters, handler)
    fake = FakeClient(
        TimeoutError(),
        _response(
            "I will check.",
            _tool_call("model", "lookup", '{"kind":"model"}'),
            _tool_call("list", "lookup", '{"kind":"list"}'),
        ),
        _response(None, _tool_call("dict", "lookup"), _tool_call("text", "lookup")),
        _response("done"),
    )
    client = _role_client(llm_config, fake)
    callback = Mock()
    client.set_usage_callback(callback)

    assert (
        client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, tools=[tool])
        == "done"
    )

    assert len(fake.calls) == 4
    assert [event.kwargs["retries"] for event in callback.call_args_list] == [1, 0, 0]
    assert [event.kwargs["input_tokens"] for event in callback.call_args_list] == [0, 0, 0]
    assert handler.call_args_list == [
        call({"kind": "model"}),
        call({"kind": "list"}),
        call({}),
        call({}),
    ]
    assert fake.calls[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a session",
                "parameters": parameters,
            },
        }
    ]
    messages = fake.calls[-1]["messages"]
    assert messages[2]["content"] == "I will check."
    assert messages[2]["tool_calls"][0] == {
        "id": "model",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"kind":"model"}'},
    }
    replies = [message for message in messages if message["role"] == "tool"]
    assert all(message.keys() == {"role", "tool_call_id", "content"} for message in replies)
    assert [message["tool_call_id"] for message in replies] == ["model", "list", "dict", "text"]
    assert "研究" in replies[0]["content"]
    assert [json.loads(message["content"]) for message in replies] == [
        {"session": "2026-01-02", "label": "研究"},
        [{"session": "2026-01-02", "label": "研究"}],
        {"total": 2},
        "完成",
    ]


def test_tool_errors_are_returned_to_the_model(llm_config: LLMConfig) -> None:
    handler = Mock(side_effect=ValueError("session unavailable"))
    tool = ToolSpec("lookup", "Look up a session", {}, handler)
    fake = FakeClient(
        _response(
            None,
            _tool_call("bad_json", "lookup", "{"),
            _tool_call("bad_shape", "lookup", "[]"),
            _tool_call("unknown", "missing"),
            _tool_call("handler_error", "lookup"),
        ),
        _response("recovered"),
    )
    client = _role_client(llm_config, fake)

    assert (
        client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, tools=[tool])
        == "recovered"
    )

    handler.assert_called_once_with({})
    replies = fake.calls[-1]["messages"][3:]
    errors = [json.loads(message["content"])["error"] for message in replies]
    assert errors[0].startswith("Invalid JSON arguments:")
    assert errors[1] == "Invalid JSON arguments: expected a JSON object"
    assert errors[2:] == ["Unknown tool: missing", "session unavailable"]


@pytest.mark.parametrize("max_tool_rounds", [0, 2])
def test_tool_round_cap_requests_one_final_answer_without_tools(
    llm_config: LLMConfig, max_tool_rounds: int
) -> None:
    handler = Mock(return_value={"found": True})
    tool = ToolSpec("lookup", "Look up a session", {}, handler)
    tool_responses = [
        _response(None, _tool_call(str(round_index), "lookup"))
        for round_index in range(max_tool_rounds)
    ]
    fake = FakeClient(*tool_responses, _response("final", _tool_call("ignored", "lookup")))
    client = _role_client(llm_config, fake)

    assert (
        client.complete_text(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT,
            tools=[tool],
            max_tool_rounds=max_tool_rounds,
        )
        == "final"
    )

    assert handler.call_count == max_tool_rounds
    assert len(fake.calls) == max_tool_rounds + 1
    assert all("tools" in request for request in fake.calls[:-1])
    assert "tools" not in fake.calls[-1]
    messages = fake.calls[-1]["messages"]
    assert len([message for message in messages if message["role"] == "tool"]) == max_tool_rounds
    assert messages[-1]["role"] == "user"
    assert "Tool calls are exhausted" in messages[-1]["content"]


def test_tool_round_cap_rejects_empty_final_response(llm_config: LLMConfig) -> None:
    tool = ToolSpec("lookup", "Look up a session", {}, Mock(return_value={}))
    fake = FakeClient(
        _response(None, _tool_call("first", "lookup")),
        _response(None, _tool_call("ignored", "lookup")),
    )
    client = _role_client(llm_config, fake)

    with pytest.raises(LLMInvocationError, match="no final answer"):
        client.complete_text(
            system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, tools=[tool], max_tool_rounds=1
        )

    assert len(fake.calls) == 2
    assert "tools" not in fake.calls[-1]


def test_structured_completion_corrects_empty_reply_at_tool_round_cap(
    llm_config: LLMConfig,
) -> None:
    tool = ToolSpec("lookup", "Look up a session", {}, Mock(return_value={}))
    fake = FakeClient(
        _response(None, _tool_call("first", "lookup")),
        _response(None, _tool_call("ignored", "lookup")),
        _response('{"title":"Session","count":2}'),
    )
    client = _role_client(llm_config, fake)

    assert client.complete_structured(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        response_model=Summary,
        tools=[tool],
        max_tool_rounds=1,
        max_schema_retries=1,
    ) == Summary(title="Session", count=2)

    assert len(fake.calls) == 3
    final_request, correction_request = fake.calls[1:]
    assert "tools" not in final_request
    assert "tools" not in correction_request
    messages = correction_request["messages"]
    assert messages[:-2] == final_request["messages"]
    assert messages[-2] == {"role": "assistant", "content": ""}
    assert "Correct the previous response" in messages[-1]["content"]


def test_unimplemented_tool_propagates_immediately(llm_config: LLMConfig) -> None:
    error = NotImplementedError("lookup service is not implemented")
    handler = Mock(side_effect=error)
    tool = ToolSpec("lookup", "Look up a session", {}, handler)
    fake = FakeClient(
        _response(None, _tool_call("first", "lookup"), _tool_call("second", "lookup")),
        _response("unused"),
    )
    client = _role_client(llm_config, fake)

    with pytest.raises(NotImplementedError) as exc_info:
        client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, tools=[tool])

    assert exc_info.value is error
    handler.assert_called_once_with({})
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    ("raw_text", "payload"),
    [
        (' \n{"count": 1}\t', '{"count": 1}'),
        (" 42 ", "42"),
        ('Here:\n```json\n{"count": 1}\n```\nDone.', '{"count": 1}'),
        ("```json\n{bad}\n```\n```\n[1, 2]\n```", "[1, 2]"),
        ('Earlier {"count": 1}.\n```JSON\n{"count": 2}\n```', '{"count": 2}'),
        (
            'Look [aside] and {invalid}. Use {"nested": [{"count": 1}]} here.',
            '{"nested": [{"count": 1}]}',
        ),
        ('Broken {"nested": {"count": 1},} followed by {"count": 2}.', '{"count": 2}'),
        (
            r'Answer: [{"text":"literal } ] \" \\ [ {"}, [2]] done.',
            r'[{"text":"literal } ] \" \\ [ {"}, [2]]',
        ),
    ],
)
def test_extract_json_payload(raw_text: str, payload: str) -> None:
    assert extract_json_payload(raw_text) == payload


def test_extract_json_payload_reports_exact_parse_error() -> None:
    with pytest.raises(StructuredOutputError, match="Expecting property name") as exc_info:
        extract_json_payload('Here:\n```json\n{"count": 1,}\n```')

    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)


@pytest.mark.parametrize("response", [_response(" \n"), {"choices": []}])
def test_empty_completion_fails_after_reporting_usage(
    llm_config: LLMConfig, response: SimpleNamespace | dict[str, Any]
) -> None:
    fake = FakeClient(response)
    client = _role_client(llm_config, fake)
    callback = Mock()
    client.set_usage_callback(callback)

    with pytest.raises(LLMInvocationError, match="no (answer|message)"):
        client.complete_text(system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT)

    assert len(fake.calls) == 1
    callback.assert_called_once_with(
        role="researcher", model=client.model, input_tokens=0, output_tokens=0, retries=0
    )


@pytest.mark.parametrize(
    "raw_text",
    [
        '{"title":"Session","count":2}',
        '```json\n{"title":"Session","count":2}\n```',
        'Here is the summary: {"title":"Session","count":2}.',
    ],
)
def test_structured_completion_accepts_common_json_formats(
    llm_config: LLMConfig, raw_text: str
) -> None:
    fake = FakeClient(_response(raw_text))
    client = _role_client(llm_config, fake)

    assert client.complete_structured(
        system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Summary
    ) == Summary(title="Session", count=2)
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "raw_text",
    [
        'Example:\n```json\n{"example":true}\n```\nAnswer:\n'
        '```json\n{"title":"Session","count":2}\n```',
        'Example:\n```json\n{"example":true}\n```\nAnswer: {"title":"Session","count":2}.',
        'Example: {"example":true}. Answer: {"title":"Session","count":2}.',
    ],
)
def test_structured_completion_validates_later_json_candidates(
    llm_config: LLMConfig, raw_text: str
) -> None:
    fake = FakeClient(_response(raw_text))
    client = _role_client(llm_config, fake)

    assert extract_json_payload(raw_text) == '{"example":true}'
    assert client.complete_structured(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        response_model=Summary,
        max_schema_retries=0,
    ) == Summary(title="Session", count=2)
    assert len(fake.calls) == 1


def test_schema_corrections_keep_tool_history_and_include_error_details(
    llm_config: LLMConfig,
) -> None:
    malformed = '{"title":"Session","count":2,}'
    wrong_type = '{"title":"Session","count":"many"}'
    fake = FakeClient(
        _response(None, _tool_call("first", "lookup")),
        _response(malformed),
        _response(wrong_type),
        _response('{"title":"Session","count":2}'),
    )
    client = _role_client(llm_config, fake)
    callback = Mock()
    client.set_usage_callback(callback)
    handler = Mock(return_value={"count": 2})
    tool = ToolSpec("lookup", "Look up a session", {}, handler)

    assert client.complete_structured(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        response_model=Summary,
        tools=[tool],
    ) == Summary(title="Session", count=2)

    handler.assert_called_once_with({})
    assert len(fake.calls) == callback.call_count == 4
    assert all("tools" not in request for request in fake.calls[2:])
    first_correction, second_correction = [request["messages"] for request in fake.calls[2:]]
    assert first_correction[:-2] == fake.calls[1]["messages"]
    assert first_correction[-2] == {"role": "assistant", "content": malformed}
    assert first_correction[-1]["role"] == "user"
    assert "Expecting property name" in first_correction[-1]["content"]
    assert second_correction[:-2] == first_correction
    assert second_correction[-2] == {"role": "assistant", "content": wrong_type}
    assert second_correction[-1]["role"] == "user"
    assert "int_parsing" in second_correction[-1]["content"]
    assert all(
        "Expected fields: title, count" in history[-1]["content"]
        for history in (first_correction, second_correction)
    )


@pytest.mark.parametrize("max_schema_retries", [0, 2])
def test_schema_correction_stops_at_configured_limit(
    llm_config: LLMConfig, max_schema_retries: int
) -> None:
    invalid = _response('{"title":"Session"}')
    fake = FakeClient(*([invalid] * (1 + max_schema_retries)), _response("unused"))
    client = _role_client(llm_config, fake)

    with pytest.raises(StructuredOutputError, match="Summary validation") as exc_info:
        client.complete_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT,
            response_model=Summary,
            max_schema_retries=max_schema_retries,
        )

    assert isinstance(exc_info.value.__cause__, ValidationError)
    assert "Field required" in str(exc_info.value)
    assert len(fake.calls) == 1 + max_schema_retries
