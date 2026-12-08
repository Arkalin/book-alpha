"""Private stdio transport for the official Codex app-server."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import signal
import stat
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

SUPPORTED_VERSION = "0.174.0"
LOGIN_HINT = "Run python scripts/codex_auth.py login to authorize BookAlpha with ChatGPT."
_MAX_FRAME = 8 * 1024 * 1024
_DISABLED_FEATURES = (
    "code_mode",
    "shell_tool",
    "multi_agent",
    "multi_agent_v2",
    "apps",
    "plugins",
    "remote_plugin",
    "hooks",
    "memories",
    "goals",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "image_generation",
    "skill_mcp_dependency_install",
    "sleep_tool",
    "tool_suggest",
    "view_image",
)
_SETTINGS = (
    'model_provider="openai"',
    'forced_login_method="chatgpt"',
    'cli_auth_credentials_store="file"',
    'approval_policy="never"',
    'sandbox_mode="read-only"',
    'web_search="disabled"',
    "mcp_servers={}",
    "project_doc_max_bytes=0",
    *(f"features.{name}=false" for name in _DISABLED_FEATURES),
)


class CodexError(RuntimeError):
    """A safe, user-facing error with no raw account, prompt or server data."""


class CodexTimeout(CodexError):
    """The client did not respond in time."""


class CodexRPCError(CodexError):
    def __init__(self, code: object) -> None:
        super().__init__("The Codex client rejected a request.")
        self.code = code


class CodexAuthorizationError(CodexError):
    def __init__(self, reason: str) -> None:
        super().__init__(f"{reason} {LOGIN_HINT}")


def _credential_home() -> Path:
    override = os.getenv("BOOKALPHA_CODEX_STATE_DIR")
    root = (
        Path(override).expanduser().resolve()
        if override
        else (Path.home() / ".bookalpha" / "codex-oauth").resolve()
    )
    repo = Path(__file__).resolve().parents[3]
    existing_caches = {Path.home() / ".codex"}
    if inherited := os.getenv("CODEX_HOME"):
        existing_caches.add(Path(inherited).expanduser())
    if root.is_relative_to(repo) or any(
        root.is_relative_to(path.resolve()) for path in existing_caches
    ):
        raise CodexError("Use a private BookAlpha directory outside the repo and Codex home.")
    home = root / "profile"
    try:
        root.parent.mkdir(parents=True, exist_ok=True)
        for directory in (root, home):
            directory.mkdir(mode=0o700, exist_ok=True)
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise CodexError("The BookAlpha Codex directory must be private (mode 0700).")
        # This profile belongs to the adapter, not another installation's settings.
        config = home / "config.toml"
        if config.exists() or config.is_symlink() or (home / "auth.json").is_symlink():
            raise CodexError("The BookAlpha Codex profile contains unsupported local settings.")
    except OSError:
        raise CodexError("Cannot prepare the private BookAlpha Codex directory.") from None
    return home


class AppServer:
    def __init__(self, proc: subprocess.Popen[bytes], cwd: Path) -> None:
        assert proc.stdin is not None and proc.stdout is not None
        self.cwd = cwd
        self._reader = proc.stdout.fileno()
        self._writer = proc.stdin.fileno()
        os.set_blocking(self._reader, False)
        os.set_blocking(self._writer, False)
        self._buffer = bytearray()
        self._next_id = 0

    @staticmethod
    def _time_left(deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CodexTimeout("The Codex operation timed out.")
        return remaining

    @classmethod
    def _wait(cls, fd: int, event: int, deadline: float) -> None:
        with selectors.DefaultSelector() as selector:
            selector.register(fd, event)
            if not selector.select(cls._time_left(deadline)):
                raise CodexTimeout("The Codex operation timed out.")

    def send(self, message: dict[str, Any], deadline: float) -> None:
        data = memoryview(json.dumps(message, ensure_ascii=False).encode() + b"\n")
        if len(data) > _MAX_FRAME:
            raise CodexError("The request is too large for the Codex transport.")
        while data:
            self._wait(self._writer, selectors.EVENT_WRITE, deadline)
            try:
                data = data[os.write(self._writer, data) :]
            except BlockingIOError:
                continue
            except OSError:
                raise CodexError("The Codex client disconnected.") from None

    def receive(self, deadline: float) -> dict[str, Any]:
        while True:
            self._time_left(deadline)
            end = self._buffer.find(b"\n")
            if end >= 0:
                line = bytes(self._buffer[:end])
                del self._buffer[: end + 1]
                break
            if len(self._buffer) >= _MAX_FRAME:
                raise CodexError("A Codex protocol message exceeded the size limit.")
            self._wait(self._reader, selectors.EVENT_READ, deadline)
            try:
                chunk = os.read(self._reader, min(65536, _MAX_FRAME - len(self._buffer)))
            except BlockingIOError:
                continue
            except OSError:
                raise CodexError("The Codex client disconnected.") from None
            if not chunk:
                raise CodexError("The Codex client disconnected.")
            self._buffer.extend(chunk)
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            raise CodexError("The Codex client sent an invalid protocol message.") from None
        if not isinstance(message, dict):
            raise CodexError("The Codex client sent an invalid protocol message.")
        if "id" in message and "method" in message:
            # Server-to-client actions (including approval and token requests) are never allowed.
            raise CodexError("The Codex client requested an action that BookAlpha does not allow.")
        return message

    def request(
        self,
        method: str,
        params: dict[str, Any],
        deadline: float,
        *,
        notifications: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        self.send({"id": request_id, "method": method, "params": params}, deadline)
        while True:
            message = self.receive(deadline)
            if "id" not in message:
                if notifications is not None:
                    if len(notifications) >= 64:
                        raise CodexError("Too many notifications preceded the Codex response.")
                    notifications.append(message)
                continue
            if message["id"] != request_id:
                raise CodexError("The Codex client sent an unexpected response.")
            if isinstance(message.get("error"), dict):
                raise CodexRPCError(message["error"].get("code"))
            result = message.get("result")
            if not isinstance(result, dict):
                raise CodexError("The Codex client sent an invalid response.")
            return result

    def require_chatgpt(self, deadline: float) -> None:
        result = self.request("account/read", {"refreshToken": False}, deadline)
        account = result.get("account")
        if result.get("requiresOpenaiAuth") is not True or not (
            isinstance(account, dict) and account.get("type") == "chatgpt"
        ):
            raise CodexAuthorizationError("No BookAlpha Codex ChatGPT session is available.")

    def require_tools_disabled(self, deadline: float) -> None:
        result = self.request("experimentalFeature/list", {"limit": 1000}, deadline)
        features = result.get("data")
        if not isinstance(features, list):
            raise CodexError("Codex could not confirm its disabled tool settings.")
        disabled = {
            feature["name"]
            for feature in features
            if isinstance(feature, dict)
            and isinstance(feature.get("name"), str)
            and feature.get("enabled") is False
        }
        if not disabled.issuperset(_DISABLED_FEATURES):
            raise CodexError("Codex could not confirm its disabled tool settings.")


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    for pipe in (proc.stdin, proc.stdout):
        if pipe is not None:
            pipe.close()


@contextmanager
def open_app_server(deadline: float) -> Iterator[AppServer]:
    if os.name != "posix":
        raise CodexError("BookAlpha's Codex provider requires macOS or Linux.")
    binary = shutil.which("codex")
    if binary is None:
        raise CodexError(f"Install the official Codex CLI {SUPPORTED_VERSION} on PATH.")
    binary = str(Path(binary).resolve())
    home = _credential_home()
    with TemporaryDirectory(dir="/tmp", prefix="bookalpha-codex-") as scratch:
        cwd = Path(scratch).resolve()
        # No parent environment (API keys, project roots, proxy or endpoint overrides)
        # is inherited. PATH selects the executable above, not tools inside the child.
        env = {
            "PATH": os.defpath,
            "HOME": str(cwd),
            "TMPDIR": str(cwd),
            "CODEX_HOME": str(home),
        }
        try:
            version = subprocess.run(
                [binary, "--version"],
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=AppServer._time_left(deadline),
                check=True,
            ).stdout.strip()
        except subprocess.TimeoutExpired:
            raise CodexTimeout("The Codex client did not start in time.") from None
        except (OSError, subprocess.CalledProcessError):
            raise CodexError("Cannot start the Codex client.") from None
        if version != f"codex-cli {SUPPORTED_VERSION}".encode():
            raise CodexError(f"BookAlpha requires official Codex CLI {SUPPORTED_VERSION}.")

        args = [binary, "app-server", "--listen", "stdio://", "--strict-config"]
        for setting in _SETTINGS:
            args.extend(("-c", setting))
        args.extend(("-c", f"log_dir={json.dumps(str(cwd))}"))
        try:
            proc = subprocess.Popen(
                args,
                cwd=cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            raise CodexError("Cannot start the Codex app-server.") from None
        try:
            server = AppServer(proc, cwd)
            server.request(
                "initialize",
                {
                    "clientInfo": {"name": "bookalpha", "title": "BookAlpha", "version": "0.1.0"},
                    "capabilities": {"experimentalApi": True},
                },
                deadline,
            )
            server.send({"method": "initialized"}, deadline)
            yield server
        finally:
            _stop(proc)
