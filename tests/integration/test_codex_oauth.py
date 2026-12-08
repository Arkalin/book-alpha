"""Run the actual CLI with isolated credentials, synthetic Train/Valid and local models."""

from __future__ import annotations

import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from tests.data.sample import make_sample

from bookalpha.agents.memory import load_evolution_tree, load_manifest
from bookalpha.config import load_experiment_config, save_config_snapshot
from bookalpha.data.prepare import build_providers

_REPLIES = (
    json.dumps(
        {
            "name": "intraday spread",
            "factor_family": "reversal",
            "derivation_type": "first_principles",
            "creative_extension": {
                "delta_from_source": "Independent proposal",
                "economic_mechanism": "Temporary intraday price pressure",
                "formula_latex": "close - vwap",
            },
        }
    ),
    json.dumps(
        {
            "decision": "APPROVE",
            "reject_reason_category": "none",
            "grounding_feedback": "No source claimed",
            "extension_feedback": "Causal price inputs only",
        }
    ),
    "def compute_factor(df):\n    return df.close - df.vwap",
)


@pytest.fixture
def legacy_endpoint():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), body["model"]))
            if len(calls) > len(_REPLIES):
                self.send_error(400)
                return
            response = json.dumps(
                {
                    "choices": [{"message": {"content": _REPLIES[len(calls) - 1]}}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 7},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", calls
        finally:
            server.shutdown()
            thread.join(timeout=2)


@pytest.mark.parametrize("provider", ["codex_oauth", "openai_compatible"])
def test_evolution_cli_routes_auth_without_fallback(
    provider,
    repo_root,
    tmp_path,
    codex_state,
    legacy_endpoint,
):
    pytest.importorskip("qlib")
    pytest.importorskip("langgraph.graph")
    pytest.importorskip("tenacity")
    pytest.importorskip("openai")
    base_url, api_calls = legacy_endpoint
    experiment = (
        "codex-oauth-astra-xhigh.yaml" if provider == "codex_oauth" else "ablations/no_rag.yaml"
    )
    cfg = make_sample(
        load_experiment_config(
            repo_root / "configs" / experiment,
            {
                "evolution.use_idea_rag": False,
                "evolution.use_remediation_rag": False,
            },
        ),
        tmp_path,
    )
    cfg.evolution.budget = 1
    config = save_config_snapshot(cfg, tmp_path / "experiment.yaml")
    env = {
        "HOME": str(tmp_path),
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "BOOKALPHA_CODEX_STATE_DIR": str(codex_state),
        "PYTHON_DOTENV_DISABLED": "1",
        "LLM_BASE_URL": base_url,
        "LLM_API_KEY": "local-legacy-fixture",
    }
    runs = Path(cfg.base.paths.runs_dir)

    def invoke(script, *args):
        return subprocess.run(
            [sys.executable, str(repo_root / "scripts" / script), *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def run(name):
        return invoke("run_evolution.py", "--config", str(config), "--exp-id", name)

    if provider == "codex_oauth":
        missing = run("must-not-start")
        assert missing.returncode == 1 and "codex_auth.py login" in missing.stderr
        assert not runs.exists() and not api_calls
        critic_question = {
            "method": "item/completed",
            "params": {
                "item": {
                    "id": "critic-question",
                    "type": "agentMessage",
                    "text": "private fixture text",
                    "questions": [{"title": "private fixture question"}],
                },
            },
        }
        (codex_state / "fixture.json").write_text(
            json.dumps(
                {
                    "turns": [
                        {"text": _REPLIES[0]},
                        {"events": [critic_question]},
                        {"text": _REPLIES[1]},
                        {"text": _REPLIES[2]},
                        {"error": "unauthorized"},
                    ],
                }
            )
        )
        signed_in = invoke("codex_auth.py", "login")
        assert signed_in.returncode == 0, signed_in.stderr
        status = invoke("codex_auth.py", "status")
        assert status.returncode == 0, status.stderr
        assert "cached Codex ChatGPT session" in status.stdout

    path = build_providers(cfg.base, include_test=False)
    assert not (path / "holdout").exists()
    completed = run("completed")
    assert completed.returncode == 0, completed.stderr
    run_dir = runs / "completed"
    assert completed.stdout.strip().endswith(str(run_dir))
    manifest = load_manifest(run_dir)
    assert (manifest.status, manifest.evaluated) == ("completed", 1)
    (node,) = load_evolution_tree(run_dir)
    assert node.sandbox_report.passed
    snapshot = (run_dir / "config_snapshot.yaml").read_text()
    assert provider in snapshot and "local-legacy-fixture" not in snapshot
    if provider == "codex_oauth":
        assert "item_type=agentMessage, has_questions=True" in completed.stderr
        assert "private fixture" not in completed.stderr
        expired = run("expired")
        assert expired.returncode == 1 and "codex_auth.py login" in expired.stderr
        assert load_manifest(runs / "expired").status == "failed"
        assert not api_calls
        requests = [
            json.loads(line)
            for line in (codex_state / "profile" / "rpc.jsonl").read_text().splitlines()
        ]
        turns = [req["params"] for req in requests if req["method"] == "turn/start"]
        assert [turn["effort"] for turn in turns] == ["xhigh"] * 5
        assert turns[1]["input"] == turns[2]["input"]
        assert turns[1]["threadId"] != turns[2]["threadId"]
        assert "outputSchema" not in turns[1] and "outputSchema" not in turns[2]
        assert {req["params"]["model"] for req in requests if req["method"] == "thread/start"} == {
            "gpt-6.2-astra"
        }
    else:
        assert not codex_state.exists()
        assert api_calls == [
            ("/v1/chat/completions", "Bearer local-legacy-fixture", "gpt-4.1"),
            ("/v1/chat/completions", "Bearer local-legacy-fixture", "gpt-4.1-mini"),
            ("/v1/chat/completions", "Bearer local-legacy-fixture", "gpt-4.1-mini"),
        ]
