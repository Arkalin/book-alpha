from __future__ import annotations

import json
import os
from pathlib import Path
from time import monotonic

import pytest
from pydantic import BaseModel
from scripts import codex_auth

from bookalpha.config import load_experiment_config
from bookalpha.utils.codex import CodexAuthorizationError, CodexError, CodexTimeout, open_app_server
from bookalpha.utils.codex_completion import CodexCompletion, CodexDisallowedActionError
from bookalpha.utils.llm import ToolSpec, create_llm_client

REPO = Path(__file__).resolve().parents[2]


def test_stdio_handshake_uses_private_profile_and_cleans_up(codex_state, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "legacy-key")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://alternate.invalid")
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.invalid")
    deadline = monotonic() + 3
    with open_app_server(deadline) as server:
        assert server.request("account/read", {"refreshToken": False}, deadline)["account"] is None
        report = json.loads((codex_state / "profile" / "test.json").read_text())
        cwd = Path(report["cwd"])
        assert cwd == server.cwd and not cwd.is_relative_to(REPO)
        assert report["env"]["HOME"] == str(cwd)
        assert report["env"]["CODEX_HOME"] == str(codex_state / "profile")
        assert not {"LLM_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "HTTPS_PROXY"}.intersection(
            report["env"]
        )
        assert (codex_state / "profile").stat().st_mode & 0o777 == 0o700
    assert not cwd.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(report["pid"], 0)


@pytest.mark.parametrize(
    ("mode", "error", "message"),
    [("stall", CodexTimeout, "timed out"), ("invalid", CodexError, "invalid protocol")],
)
def test_transport_stops_on_unusable_stdout(codex_state, mode, error, message):
    deadline = monotonic() + 3
    with pytest.raises(error, match=message), open_app_server(deadline) as server:
        server.request(f"test/{mode}", {}, monotonic() + 0.5)
    report = json.loads((codex_state / "profile" / "test.json").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(report["pid"], 0)


def _records(state):
    lines = (state / "profile" / "rpc.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _requests(state):
    return [record["method"] for record in _records(state)]


def test_login_status_logout_and_relogin(codex_state, capsys):
    assert codex_auth.main(["status"]) == 1
    assert "codex_auth.py login" in capsys.readouterr().err
    (codex_state / "profile" / "fake-session").write_text("apiKey")
    assert codex_auth.main(["status"]) == 1
    assert codex_auth.main(["login"]) == 0
    assert codex_auth.main(["status"]) == 0
    captured = capsys.readouterr()
    assert "https://auth.openai.com/test" in captured.out
    assert "cached Codex ChatGPT session" in captured.out
    assert "must-not-print@example.invalid" not in captured.out + captured.err
    assert codex_auth.main(["logout"]) == 0
    assert codex_auth.main(["status"]) == 1
    assert codex_auth.main(["login"]) == 0
    assert not any(method.startswith(("thread/", "turn/")) for method in _requests(codex_state))


def test_login_cancel_sends_cancel_to_official_protocol(codex_state, monkeypatch, capsys):
    codex_state.mkdir(mode=0o700)
    (codex_state / "fixture.json").write_text('{"login":"pending"}')

    def interrupt(_url):
        raise KeyboardInterrupt

    monkeypatch.setattr(codex_auth, "_show_auth_url", interrupt)
    assert codex_auth.main(["login"]) == 130
    assert "cancelled" in capsys.readouterr().err
    assert _requests(codex_state) == ["initialize", "account/login/start", "account/login/cancel"]


def test_login_failure_is_sanitized(codex_state, capsys):
    codex_state.mkdir(mode=0o700)
    (codex_state / "fixture.json").write_text('{"login":"failed"}')
    assert codex_auth.main(["login"]) == 1
    captured = capsys.readouterr()
    assert "signed in" not in captured.out
    assert "login did not complete" in captured.err and "private" not in captured.err
    assert _requests(codex_state) == ["initialize", "account/login/start"]


def _prepare(state, **options):
    (state / "profile").mkdir(mode=0o700, parents=True)
    state.chmod(0o700)
    (state / "profile" / "fake-session").write_text("chatgpt")
    (state / "fixture.json").write_text(json.dumps(options))


def _role(on_usage=None, overlay="codex-oauth.yaml"):
    pytest.importorskip("tenacity")
    config = load_experiment_config(REPO / "configs" / overlay)
    return create_llm_client(config.llm, role="researcher", on_usage=on_usage)


class Output(BaseModel):
    label: str


def test_codex_text_structured_retry_and_usage(codex_state):
    _prepare(
        codex_state,
        turns=[
            {"text": "text answer"},
            {"text": '{"not_a_label": true}'},
            {"text": '{"label": "fixed"}'},
        ],
    )
    usage = []
    client = _role(lambda **entry: usage.append(entry))
    assert client.complete_text(system_prompt="system", user_prompt="prompt") == "text answer"
    assert (
        client.complete_structured(
            system_prompt="system", user_prompt="prompt", response_model=Output
        ).label
        == "fixed"
    )
    assert len(usage) == 3
    assert all(
        (row["input_tokens"], row["output_tokens"], row["retries"]) == (13, 7, 0) for row in usage
    )
    records = (codex_state / "profile" / "rpc.jsonl").read_text()
    assert "Correct the previous response" in records
    assert all(
        "effort" not in req["params"]
        for req in map(json.loads, records.splitlines())
        if req["method"] == "turn/start"
    )


def test_codex_retrieval_is_app_owned_and_bounded(codex_state):
    _prepare(
        codex_state,
        turns=[
            {
                "effort": "xhigh",
                "text": json.dumps(
                    {
                        "type": "tool",
                        "text": "",
                        "name": "lookup",
                        "arguments_json": '{"query":"test"}',
                    }
                ),
            },
            {"text": '{"label": "after retrieval"}', "effort": "xhigh"},
        ],
    )
    called = []

    def lookup(args):
        called.append(args)
        return {"answer": "fixture only"}

    result = _role(overlay="codex-oauth-astra-xhigh.yaml").complete_structured(
        system_prompt="system",
        user_prompt="prompt",
        response_model=Output,
        tools=[ToolSpec("lookup", "Bounded test lookup", {"type": "object"}, lookup)],
        max_tool_rounds=1,
    )
    assert result.label == "after retrieval"
    assert called == [{"query": "test"}]
    records = [
        json.loads(line)
        for line in (codex_state / "profile" / "rpc.jsonl").read_text().splitlines()
    ]
    turns = [req["params"] for req in records if req["method"] == "turn/start"]
    assert "outputSchema" in turns[0]
    assert "outputSchema" not in turns[1]
    assert "fixture only" in turns[1]["input"][0]["text"]
    assert "Tool calls are exhausted" in turns[1]["input"][0]["text"]
    assert [turn["effort"] for turn in turns] == ["xhigh", "xhigh"]


def test_codex_rejects_unsupported_effort_before_starting_a_turn(codex_state):
    _prepare(codex_state, efforts=["low"])
    with pytest.raises(CodexError, match="does not support reasoning effort xhigh"):
        _role(overlay="codex-oauth-astra-xhigh.yaml").complete_text(
            system_prompt="system", user_prompt="synthetic only"
        )
    assert _requests(codex_state).count("model/list") == 2
    assert "thread/start" not in _requests(codex_state)


_QUESTION = {
    "type": "agentMessage",
    "id": "question-message",
    "text": "private model text",
    "questions": [{"title": "private question", "options": ["private option"]}],
}


def _event(item, method="item/started"):
    return {"method": method, "params": {"item": item}}


def _text_completion():
    return CodexCompletion("gpt-6.2-astra", 5, reasoning_effort="xhigh")(
        [
            {"role": "system", "content": "private system"},
            {"role": "user", "content": "private prompt"},
        ],
        tools=(),
    )


@pytest.mark.parametrize(
    ("wire_type", "safe_type"),
    [
        ("commandExecution", "commandExecution"),
        ("fileChange", "fileChange"),
        ("webSearch", "webSearch"),
        ("mcpToolCall", "mcpToolCall"),
        ("dynamicToolCall", "dynamicToolCall"),
        ("collabAgentToolCall", "collabAgentToolCall"),
        ("subAgentActivity", "subAgentActivity"),
        ("imageView", "imageView"),
        ("imageGeneration", "imageGeneration"),
        ("sleep", "sleep"),
        ("functionCallOutput", "functionCallOutput"),
        ("hookPrompt", "hookPrompt"),
        ("enteredReviewMode", "enteredReviewMode"),
        ("exitedReviewMode", "exitedReviewMode"),
        ("private text disguised as a type", "unknown"),
        ({"credential": "private token"}, "unknown"),
    ],
)
def test_codex_rejects_action_items_with_only_schema_metadata(codex_state, wire_type, safe_type):
    item = {
        "type": wire_type,
        "command": "private command",
        "arguments": {"credential": "private token"},
        "text": "private model text",
    }
    _prepare(codex_state, turns=[{"events": [_event(item)]}])
    with pytest.raises(CodexDisallowedActionError) as error:
        _text_completion()
    assert f"item_type={safe_type}, has_questions=False" in str(error.value)
    assert "private" not in str(error.value)
    assert _requests(codex_state).count("turn/start") == 1


@pytest.mark.parametrize("where", ["start_items", "completed_items", "item/completed"])
def test_codex_checks_action_items_outside_start_notifications(codex_state, where):
    item = {"type": "commandExecution", "status": "completed", "text": "private model text"}
    if where.startswith("item/"):
        outcome = {"events": [_event(item, where)]}
    else:
        outcome = {where: [item]}
    _prepare(codex_state, turns=[{**outcome, "text": "not safe to return"}])
    with pytest.raises(CodexDisallowedActionError, match="item_type=commandExecution") as error:
        _text_completion()
    assert "private" not in str(error.value)
    assert _requests(codex_state).count("turn/start") == 1


@pytest.mark.parametrize("with_answer", [True, False])
def test_codex_does_not_use_passive_items_as_an_answer(codex_state, with_answer):
    items = [
        {"type": "contextCompaction", "id": "compaction"},
        {"type": "plan", "id": "plan", "text": "not an answer"},
    ]
    outcome = {
        "events": [_event(item, "item/completed") for item in items],
        "completed_items": items,
    }
    if with_answer:
        outcome["text"] = "final answer"
    _prepare(codex_state, turns=[outcome])
    if with_answer:
        assert _text_completion()["choices"][0]["message"]["content"] == "final answer"
    else:
        with pytest.raises(CodexError, match="no final text answer"):
            _text_completion()
    assert _requests(codex_state).count("turn/start") == 1


@pytest.mark.parametrize("recover", [True, False])
def test_codex_retries_only_in_a_fresh_isolated_thread(codex_state, caplog, recover):
    rejected = {
        "events": [_event(_QUESTION, "item/completed")],
        "text": "private rejected answer",
        "effort": "xhigh",
    }
    accepted = {"text": '{"label": "fixed"}', "effort": "xhigh"}
    _prepare(codex_state, turns=[rejected, accepted] if recover else [rejected] * 3)
    metadata = "item_type=agentMessage, has_questions=True"
    if recover:
        result = _text_completion()
        assert json.loads(result["choices"][0]["message"]["content"]) == {"label": "fixed"}
    else:
        with pytest.raises(CodexDisallowedActionError) as error:
            _text_completion()
        assert metadata in str(error.value) and "private" not in str(error.value)
    count = 2 if recover else 3
    records = _records(codex_state)
    threads = [rec["params"] for rec in records if rec["method"] == "thread/start"]
    turns = [rec["params"] for rec in records if rec["method"] == "turn/start"]
    assert len(threads) == len(turns) == count
    assert len({thread["cwd"] for thread in threads}) == count
    assert len({turn["threadId"] for turn in turns}) == count
    assert all(turn["input"] == [{"type": "text", "text": "private prompt"}] for turn in turns)
    assert "Correction:" not in threads[0]["baseInstructions"]
    assert all(
        "Correction:" in thread["baseInstructions"]
        and "private question" not in thread["baseInstructions"]
        for thread in threads[1:]
    )
    assert caplog.text.count(metadata) == count - 1
    assert "private" not in caplog.text


@pytest.mark.parametrize(
    ("outcome", "error_type", "message"),
    [
        ({"error": "unauthorized"}, CodexAuthorizationError, "authorization was rejected"),
        ({"error": "usageLimitExceeded"}, CodexError, "usage limit"),
        ({"error": "modelNotFound"}, CodexError, "model is not available"),
        (
            {"completed_items": [{"type": "webSearch", "query": "private query"}]},
            CodexDisallowedActionError,
            "item_type=webSearch, has_questions=False",
        ),
        (
            {"completed_items": [{"type": "plan", "questions": _QUESTION["questions"]}]},
            CodexDisallowedActionError,
            "item_type=plan, has_questions=True",
        ),
    ],
)
def test_later_failure_prevents_a_question_retry(codex_state, outcome, error_type, message):
    _prepare(codex_state, turns=[{"events": [_event(_QUESTION, "item/completed")], **outcome}])
    with pytest.raises(error_type, match=message) as error:
        _text_completion()
    assert "private" not in str(error.value)
    assert _requests(codex_state).count("turn/start") == 1


def test_codex_unauthenticated_fails_without_model_request(codex_state, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "must-not-fallback")
    with pytest.raises(CodexAuthorizationError, match="codex_auth.py login"):
        _role().complete_text(system_prompt="system", user_prompt="prompt")
    assert _requests(codex_state) == ["initialize", "account/read"]


@pytest.mark.parametrize(
    ("options", "message", "turns"),
    [
        ({"unsafe": "feature"}, "disabled tool settings", 0),
        ({"unsafe": "thread"}, "isolated thread settings", 0),
        ({"unsafe": "model"}, "isolated thread settings", 0),
        ({"turns": [{"approval": True}]}, "does not allow", 1),
        (
            {"turns": [{"events": [{"method": "model/rerouted"}]}]},
            "did not use the requested model",
            1,
        ),
        ({"turns": [{"malformed": True}]}, "invalid protocol", 1),
        ({"turns": [{"error": "usageLimitExceeded"}]}, "usage limit", 1),
        ({"turns": [{"error": "unauthorized"}]}, "codex_auth.py login", 1),
        (
            {"turns": [{"error": {"responseTooManyFailedAttempts": {"httpStatusCode": 401}}}]},
            "codex_auth.py login",
            1,
        ),
    ],
)
def test_codex_closes_instead_of_replaying_or_falling_back(
    codex_state, monkeypatch, options, message, turns
):
    _prepare(codex_state, **options)
    monkeypatch.setenv("LLM_API_KEY", "must-not-fallback")
    with pytest.raises(CodexError, match=message) as error:
        _role().complete_text(system_prompt="system", user_prompt="prompt")
    assert "private" not in str(error.value) and "raw-output" not in str(error.value)
    assert _requests(codex_state).count("turn/start") == turns
    report = json.loads((codex_state / "profile" / "test.json").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(report["pid"], 0)


@pytest.mark.parametrize("events", [[], [_event(_QUESTION, "item/completed")]])
def test_codex_does_not_retry_an_in_flight_turn_after_timeout(codex_state, events):
    pytest.importorskip("tenacity")
    _prepare(codex_state, turns=[{"events": events, "stall": True}])
    config = load_experiment_config(
        REPO / "configs" / "codex-oauth-astra-xhigh.yaml",
        {"llm.roles.researcher.timeout_seconds": 1, "llm.roles.researcher.max_retries": 2},
    )
    client = create_llm_client(config.llm, role="researcher")
    with pytest.raises(CodexTimeout, match="timed out"):
        client.complete_text(system_prompt="system", user_prompt="prompt")
    assert _requests(codex_state).count("turn/start") == 1
