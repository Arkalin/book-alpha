"""Role-specific model clients with shared tool and structured output handling."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from bookalpha.config import LLMConfig, RoleConfig

T = TypeVar("T", bound=BaseModel)
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


class LLMInvocationError(RuntimeError):
    """A completion failed or did not return a usable answer."""


class StructuredOutputError(LLMInvocationError):
    """The model's answer could not be parsed or validated as structured output."""


class ToolArgumentError(ValueError):
    """User/model supplied an argument that can be corrected in the next tool round."""


class UsageCallback(Protocol):
    def __call__(
        self,
        *,
        role: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        retries: int,
    ) -> None: ...


class _CompletionTransport(Protocol):
    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    fail_on_service_error: bool = False


_JSON_FENCE = re.compile(r"```(?:json\b)?[ \t]*(.*?)```", re.IGNORECASE | re.DOTALL)
_JSON_OPENERS = re.compile(r"[\[{]")
_JSON_CLOSERS = {"{": "}", "[": "]"}


def _balanced_json_candidates(text: str) -> Iterator[str]:
    previous_end = 0
    for match in _JSON_OPENERS.finditer(text):
        start = match.start()
        if start < previous_end:
            continue
        closers = [_JSON_CLOSERS[match.group()]]
        in_string = escaped = False
        for index in range(start + 1, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char in _JSON_CLOSERS:
                closers.append(_JSON_CLOSERS[char])
            elif char in "}]":
                if char != closers.pop():
                    break
                if not closers:
                    previous_end = index + 1
                    yield text[start:previous_end]
                    break


def _json_payload_candidates(raw_text: str) -> Iterator[str]:
    stripped = raw_text.strip()
    fenced = (match.group(1).strip() for match in _JSON_FENCE.finditer(stripped))
    seen: set[str] = set()
    parse_error: json.JSONDecodeError | None = None
    for payload in chain((stripped,), fenced, _balanced_json_candidates(stripped)):
        if payload in seen:
            continue
        try:
            json.loads(payload)
        except json.JSONDecodeError as exc:
            parse_error = exc
        else:
            seen.add(payload)
            yield payload

    if not seen and parse_error is not None:
        raise StructuredOutputError(f"No valid JSON payload found. {parse_error}") from parse_error


def extract_json_payload(raw_text: str) -> str:
    """Return the first valid JSON payload from a plain, fenced, or prose-wrapped response."""
    return next(_json_payload_candidates(raw_text))


def _validate_json_payload(raw_text: str, response_model: type[T]) -> T:
    first_error: ValidationError | None = None
    for payload in _json_payload_candidates(raw_text):
        try:
            return response_model.model_validate_json(payload)
        except ValidationError as exc:
            if first_error is None:
                first_error = exc

    # The candidate iterator raises if it finds no valid JSON.
    assert first_error is not None
    raise first_error


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _message_text(message: Any) -> str:
    content = _field(message, "content")
    return content if isinstance(content, str) else ""


def _token_count(usage: Any, name: str, alternate: str) -> int:
    count = _field(usage, name)
    if not isinstance(count, int):
        count = _field(usage, alternate)
    return count if isinstance(count, int) else 0


def _tool_call_payload(call: Any) -> dict[str, Any]:
    function = _field(call, "function")
    return {
        "id": _field(call, "id"),
        "type": "function",
        "function": {"name": _field(function, "name"), "arguments": _field(function, "arguments")},
    }


def _dump_tool_model(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _run_tool(tool: ToolSpec | None, name: str, arguments: Any) -> str:
    try:
        parsed = json.loads(arguments)
    except (json.JSONDecodeError, TypeError) as exc:
        return json.dumps({"error": f"Invalid JSON arguments: {exc}"}, ensure_ascii=False)
    if not isinstance(parsed, dict):
        return json.dumps({"error": "Invalid JSON arguments: expected a JSON object"})
    if tool is None:
        return json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)

    try:
        return json.dumps(tool.handler(parsed), ensure_ascii=False, default=_dump_tool_model)
    except NotImplementedError:
        raise
    except ToolArgumentError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    except Exception as exc:
        if tool.fail_on_service_error:
            raise LLMInvocationError(f"Retrieval service failed for {tool.name}") from exc
        logging.getLogger(__name__).warning("Tool %s failed: %s", tool.name, type(exc).__name__)
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


class RoleLLMClient:
    """Run text and structured completions with settings for one configured role."""

    def __init__(
        self,
        *,
        role: str,
        role_config: RoleConfig,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        completion_transport: _CompletionTransport | None = None,
        on_usage: UsageCallback | None = None,
        retry_min_wait: float = 0.5,
        retry_max_wait: float = 8.0,
    ) -> None:
        self.role: str = role
        self.role_config: RoleConfig = role_config
        self.model: str = role_config.model
        self.on_usage: UsageCallback | None = on_usage
        self._retry_min_wait = retry_min_wait
        self._retry_max_wait = retry_max_wait
        self._completion_transport = completion_transport
        if client is None and completion_transport is None:
            from openai import OpenAI

            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=role_config.timeout_seconds,
                max_retries=0,
            )
        self._client: Any = client

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        self.on_usage = callback

    @staticmethod
    def _is_transient_error(exc: BaseException) -> bool:
        if not isinstance(exc, Exception):
            return False
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and (status in {408, 429} or status >= 500):
            return True

        try:
            from openai import (
                APIConnectionError,
                APITimeoutError,
                InternalServerError,
                RateLimitError,
            )
        except ImportError:
            return False
        return isinstance(
            exc, (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
        )

    def _report_usage(self, usage: Any, retries: int) -> None:
        callback = self.on_usage
        if callback is not None:
            callback(
                role=self.role,
                model=self.model,
                input_tokens=_token_count(usage, "prompt_tokens", "input_tokens"),
                output_tokens=_token_count(usage, "completion_tokens", "output_tokens"),
                retries=retries,
            )

    def _request(
        self, messages: list[dict[str, Any]], *, tools: Sequence[dict[str, Any]] = ()
    ) -> Any:
        from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

        options = {"tools": tools} if tools else {}
        attempts = Retrying(
            retry=retry_if_exception(self._is_transient_error),
            stop=stop_after_attempt(1 + max(0, self.role_config.max_retries)),
            wait=wait_exponential(
                multiplier=self._retry_min_wait, min=self._retry_min_wait, max=self._retry_max_wait
            ),
            reraise=True,
        )
        retries = 0
        try:
            for attempt in attempts:
                with attempt:
                    retries = attempt.retry_state.attempt_number - 1
                    if self._completion_transport is not None:
                        response = self._completion_transport(messages, tools)
                    else:
                        response = self._client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            temperature=self.role_config.temperature,
                            max_tokens=self.role_config.max_tokens,
                            **options,
                        )
        except BaseException as exc:
            self._report_usage(None, retries)
            if self._is_transient_error(exc):
                raise LLMInvocationError(
                    f"LLM request for {self.role!r} ({self.model}) failed after {retries} "
                    f"retries: {exc}"
                ) from exc
            raise

        self._report_usage(_field(response, "usage"), retries)
        choices = _field(response, "choices")
        message = _field(choices[0], "message") if choices else None
        if message is None:
            raise LLMInvocationError(f"LLM response for {self.role!r} contained no message")
        return message

    def _complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
        max_tool_rounds: int,
        *,
        allow_empty_final: bool = False,
    ) -> str:
        if not tools:
            return _message_text(self._request(messages))

        registered = {tool.name: tool for tool in tools}
        tool_definitions = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
        for _ in range(max_tool_rounds):
            message = self._request(messages, tools=tool_definitions)
            calls = _field(message, "tool_calls")
            if not calls:
                return _message_text(message)

            tool_calls = [_tool_call_payload(call) for call in calls]
            messages.append(
                {
                    "role": "assistant",
                    "content": _field(message, "content"),
                    "tool_calls": tool_calls,
                }
            )
            for call in tool_calls:
                function = call["function"]
                name = function["name"]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": _run_tool(registered.get(name), name, function["arguments"]),
                    }
                )

        messages.append(
            {"role": "user", "content": "Tool calls are exhausted. Output the final answer now."}
        )
        text = _message_text(self._request(messages))
        if not allow_empty_final and not text.strip():
            raise LLMInvocationError(f"LLM returned no final answer for {self.role!r} after tools")
        return text

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[ToolSpec] = (),
        max_tool_rounds: int = 5,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self._complete_with_tools(messages, tools, max_tool_rounds)
        if not text.strip():
            raise LLMInvocationError(f"LLM returned no answer for {self.role!r}")
        return text

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        tools: Sequence[ToolSpec] = (),
        max_tool_rounds: int = 5,
        max_schema_retries: int = 2,
    ) -> T:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self._complete_with_tools(messages, tools, max_tool_rounds, allow_empty_final=True)
        remaining_retries = max(0, max_schema_retries)
        while True:
            try:
                return _validate_json_payload(text, response_model)
            except (StructuredOutputError, ValidationError) as exc:
                if remaining_retries == 0:
                    raise StructuredOutputError(
                        f"LLM output for {self.role!r} failed {response_model.__name__} "
                        f"validation: {exc}"
                    ) from exc
                fields = ", ".join(response_model.model_fields)
                messages.extend(
                    [
                        {"role": "assistant", "content": text},
                        {
                            "role": "user",
                            "content": (
                                f"Correct the previous response and return only valid JSON for "
                                f"{response_model.__name__}. Expected fields: {fields}.\n{exc}"
                            ),
                        },
                    ]
                )
            remaining_retries -= 1
            text = _message_text(self._request(messages))


def create_llm_client(
    config: LLMConfig,
    *,
    role: str,
    on_usage: UsageCallback | None = None,
    client: Any | None = None,
) -> RoleLLMClient:
    """Resolve a configured role and construct its selected model client."""
    supported_roles = type(config.roles).model_fields
    if role not in supported_roles:
        roles = ", ".join(supported_roles)
        raise ValueError(f"Unknown LLM role {role!r}. Supported roles: {roles}")

    role_config = getattr(config.roles, role)
    api_key = base_url = None
    completion_transport: _CompletionTransport | None = None
    if client is None and config.provider.protocol == "codex_oauth":
        from .codex_completion import CodexCompletion

        if role_config.reasoning_effort is None:
            completion_transport = CodexCompletion(role_config.model, role_config.timeout_seconds)
        else:
            completion_transport = CodexCompletion(
                role_config.model,
                role_config.timeout_seconds,
                reasoning_effort=role_config.reasoning_effort,
            )
    elif client is None:
        key_env = config.provider.api_key_env
        api_key = os.environ.get(key_env, "").strip()
        if not api_key:
            raise ValueError(f"Missing LLM API key in environment variable {key_env}")
        base_url_env = config.provider.base_url_env
        base_url = os.environ.get(base_url_env, "").strip() or DEFAULT_OPENAI_BASE_URL

    return RoleLLMClient(
        role=role,
        role_config=role_config,
        api_key=api_key,
        base_url=base_url,
        client=client,
        completion_transport=completion_transport,
        on_usage=on_usage,
    )
