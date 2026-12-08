"""Deterministic, local-only fake installed into a temporary PATH by tests."""

import json
import os
import sys
import time
from pathlib import Path


def emit(**message):
    print(json.dumps(message), flush=True)


def model_turn(req, profile, options, thread):
    params = req["params"]
    assert params["environments"] == [] and params["serviceTierForTurn"] == "default"
    assert params["threadId"] == thread
    assert all(item["type"] == "text" for item in params["input"])
    index_file = profile / "turn-index"
    index = int(index_file.read_text()) if index_file.exists() else 0
    index_file.write_text(str(index + 1))
    turn = {"id": f"local-turn-{index}", "status": "inProgress", "items": []}
    event_params = {"threadId": thread, "turnId": turn["id"]}
    outcome = options["turns"][index]
    if "effort" in outcome:
        assert params["effort"] == outcome["effort"]
    emit(id=req["id"], result={"turn": {**turn, "items": outcome.get("start_items", [])}})
    if outcome.get("approval"):
        emit(id=900, method="item/commandExecution/requestApproval", params=event_params)
        return
    for event in outcome.get("events", []):
        emit(method=event["method"], params={**event_params, **event.get("params", {})})
    if outcome.get("malformed"):
        print("raw-output-must-not-be-reported", flush=True)
        return
    if outcome.get("stall"):
        time.sleep(60)
    if error := outcome.get("error"):
        turn.update(status="failed", error={"codexErrorInfo": error, "message": "private"})
    else:
        turn.update(status="completed", items=outcome.get("completed_items", []))
        if "text" in outcome:
            emit(
                method="item/completed",
                params={
                    **event_params,
                    "item": {
                        "type": "agentMessage",
                        "phase": "final_answer",
                        "text": outcome["text"],
                    },
                },
            )
        emit(
            method="thread/tokenUsage/updated",
            params={
                **event_params,
                "tokenUsage": {"total": {"inputTokens": 13, "outputTokens": 7}},
            },
        )
    emit(method="turn/completed", params={"threadId": thread, "turn": turn})


def main():
    if sys.argv[1:] == ["--version"]:
        print("codex-cli 0.174.0")
        return
    assert sys.argv[1:5] == ["app-server", "--listen", "stdio://", "--strict-config"]
    assert 'model_provider="openai"' in sys.argv
    assert 'forced_login_method="chatgpt"' in sys.argv
    assert 'cli_auth_credentials_store="file"' in sys.argv
    assert "features.shell_tool=false" in sys.argv and "features.multi_agent=false" in sys.argv
    profile = Path(os.environ["CODEX_HOME"])
    settings = profile.parent / "fixture.json"
    options = json.loads(settings.read_text()) if settings.exists() else {}
    auth = profile / "fake-session"
    thread_index = profile / "thread-index"
    thread = ""
    (profile / "test.json").write_text(
        json.dumps({"cwd": str(Path.cwd()), "env": dict(os.environ), "pid": os.getpid()})
    )
    for line in sys.stdin:
        req = json.loads(line)
        method = req["method"]
        if method == "initialized":
            continue
        with (profile / "rpc.jsonl").open("a") as log:
            log.write(json.dumps(req) + "\n")
        if method == "test/invalid":
            print("this is not JSON", flush=True)
            continue
        if method == "test/stall":
            time.sleep(60)
        if method == "initialize":
            result = {"userAgent": "test"}
        elif method == "account/read":
            assert req["params"] == {"refreshToken": False}
            account = None
            if auth.exists():
                account = {"type": auth.read_text(), "email": "must-not-print@example.invalid"}
            result = {"account": account, "requiresOpenaiAuth": True}
        elif method == "account/login/start":
            assert req["params"] == {"type": "chatgpt"}
            emit(
                id=req["id"],
                result={
                    "type": "chatgpt",
                    "loginId": "local-test",
                    "authUrl": "https://auth.openai.com/test",
                },
            )
            outcome = options.get("login", "success")
            if outcome != "pending":
                if outcome == "success":
                    auth.write_text("chatgpt")
                emit(
                    method="account/login/completed",
                    params={
                        "loginId": "local-test",
                        "success": outcome == "success",
                        "error": "private",
                    },
                )
            continue
        elif method == "account/login/cancel":
            assert req["params"] == {"loginId": "local-test"}
            result = {"status": "canceled"}
        elif method == "account/logout":
            auth.unlink(missing_ok=True)
            result = {}
        elif method == "experimentalFeature/list":
            result = {
                "data": [
                    {"name": arg.removeprefix("features.").split("=")[0], "enabled": False}
                    for arg in sys.argv
                    if arg.startswith("features.") and arg.endswith("=false")
                ]
            }
            if options.get("unsafe") == "feature":
                result["data"][0]["enabled"] = True
        elif method == "model/list":
            if "cursor" not in req["params"]:
                result = {"data": [], "nextCursor": "second-page"}
            else:
                assert req["params"]["cursor"] == "second-page"
                result = {
                    "data": [
                        {
                            "model": model,
                            "supportedReasoningEfforts": [
                                {"reasoningEffort": effort}
                                for effort in options.get("efforts", ["low", "xhigh"])
                            ],
                        }
                        for model in ("gpt-6.2-astra", "gpt-6.2-sol")
                    ]
                }
        elif method == "thread/start":
            params = req["params"]
            assert params["environments"] == [] and not params.get("dynamicTools")
            assert params["allowProviderModelFallback"] is False
            assert params["ephemeral"] is True and params["approvalPolicy"] == "never"
            assert params["sandbox"] == "read-only" and params["modelProvider"] == "openai"
            assert params["cwd"] == str(Path.cwd())
            assert "effort" not in params
            assert "text-only reply mode" in params["baseInstructions"]
            index = int(thread_index.read_text()) if thread_index.exists() else 0
            thread_index.write_text(str(index + 1))
            thread = f"local-thread-{index}"
            result = {
                "thread": {"id": thread, "ephemeral": True},
                "model": params["model"],
                "modelProvider": "openai",
                "cwd": params["cwd"],
                "sandbox": {"type": "readOnly", "networkAccess": False},
                "approvalPolicy": "never",
                "instructionSources": [],
                "runtimeWorkspaceRoots": [],
            }
            if options.get("unsafe") == "thread":
                result["sandbox"] = {"type": "dangerFullAccess"}
            elif options.get("unsafe") == "model":
                result["model"] = "unexpected-model"
        elif method == "turn/start":
            model_turn(req, profile, options, thread)
            continue
        else:
            raise AssertionError(method)
        emit(id=req["id"], result=result)


if __name__ == "__main__":
    main()
