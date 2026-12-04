"""Client-side tool calls, read back out of the conversation an agent resends on every model call.

The gateway never sees a tool run. It sees the model ask for one, and on the next request it sees the answer the
agent sends back. Chat Completions, Anthropic Messages, and Responses API items are all understood.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str | None
    arguments: object


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    output: object
    flagged_as_error: bool = False


@dataclass(frozen=True, slots=True)
class ToolExchange:
    """``failure`` is what the tool said went wrong, or None when its result does not read as a failure."""

    call: ToolCall
    output: object
    failure: str | None = None


@dataclass(frozen=True, slots=True)
class ToolChain:
    """``anchor`` names the loop. Every request of the loop repeats how the conversation opened and its first tool
    call, and two conversations rarely share both, even on a provider that reuses ids such as ``call_0``."""

    anchor: str
    continued: bool


_WRAPPED_CONTEXT: Final = re.compile(r"<([A-Za-z_][\w.-]*)>.*</\1>", re.DOTALL)
_ERROR_PREFIXES: Final = (
    "error:",
    "error executing",
    "error invoking",
    "error calling",
    "error running",
    "error while",
    "error occurred",
    "tool input validation error",
    "command failed",
    "[error]",
    "exception:",
    "traceback (most recent call last)",
    "an error occurred",
    "tool execution failed",
    "tool error",
    "failed to ",
    "failed:",
    "failure:",
    "错误:",
    "错误：",
    "失败:",
    "失败：",
)
_EXCEPTION_NAME: Final = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception)\s*[:(]")
_FALSE_MEANS_FAILED: Final = ("success", "ok", "succeeded")
_TRUE_MEANS_FAILED: Final = ("isError", "is_error", "failed")
_FAILED_STATUSES: Final = frozenset({"error", "failed", "failure"})
_MAX_FAILURE_CHARS: Final = 500
_RESPONSES_CALL_ITEMS: Final = ("function_call", "custom_tool_call")
_RESPONSES_OUTPUT_ITEMS: Final = ("function_call_output", "custom_tool_call_output")


def _mappings(value: object) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return ()
    return tuple(item for item in (_dumped(entry) for entry in value) if item is not None)


def _dumped(value: object) -> Mapping[str, object] | None:
    model_dump: Final = getattr(value, "model_dump", None)
    return as_str_mapping(model_dump() if callable(model_dump) else value)


def _call(call_id: object, name: object, arguments: object) -> Iterator[ToolCall]:
    if isinstance(call_id, str) and call_id:
        yield ToolCall(id=call_id, name=name if isinstance(name, str) else None, arguments=arguments)


def _calls_in(item: Mapping[str, object]) -> Iterator[ToolCall]:
    if item.get("type") == "function_call":
        yield from _call(item.get("call_id"), item.get("name"), item.get("arguments"))
    if item.get("type") == "custom_tool_call":
        yield from _call(item.get("call_id"), item.get("name"), item.get("input"))
    for tool_call in _mappings(item.get("tool_calls")):
        function = as_str_mapping(tool_call.get("function")) or {}
        yield from _call(tool_call.get("id"), function.get("name"), function.get("arguments"))
    for block in _mappings(item.get("content")):
        if block.get("type") == "tool_use":
            yield from _call(block.get("id"), block.get("name"), block.get("input"))


def _result(call_id: object, output: object, flagged_as_error: bool = False) -> Iterator[ToolResult]:
    if isinstance(call_id, str) and call_id:
        yield ToolResult(call_id=call_id, output=output, flagged_as_error=flagged_as_error)


def _results_in(item: Mapping[str, object]) -> Iterator[ToolResult]:
    if item.get("type") in _RESPONSES_OUTPUT_ITEMS:
        yield from _result(item.get("call_id"), item.get("output"))
    if item.get("role") == "tool":
        yield from _result(item.get("tool_call_id"), item.get("content"))
    for block in _mappings(item.get("content")):
        if block.get("type") == "tool_result":
            yield from _result(block.get("tool_use_id"), block.get("content"), block.get("is_error") is True)


def _output_texts(output: object) -> tuple[str, ...]:
    if isinstance(output, str):
        return (output,)
    return tuple(text for text in (block.get("text") for block in _mappings(output)) if isinstance(text, str))


def _json(text: object) -> object:
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _is_failure_payload(payload: Mapping[str, object]) -> bool:
    """The fields tools and protocols use to say a call failed, whatever framework wrapped the tool."""
    status: Final = payload.get("status")
    error: Final = payload.get("error")
    return (
        any(payload.get(key) is False for key in _FALSE_MEANS_FAILED)
        or any(payload.get(key) is True for key in _TRUE_MEANS_FAILED)
        or (isinstance(status, str) and status.lower() in _FAILED_STATUSES)
        or bool(error)
    )


def _says_failed(text: str) -> bool:
    """A JSON object result, possibly encoded as a string once more, that reports a failure."""
    decoded: Final = _json(text)
    payload: Final = as_str_mapping(_json(decoded) if isinstance(decoded, str) else decoded)
    return payload is not None and _is_failure_payload(payload)


def _opens_as_error(text: str) -> bool:
    return text.lower().startswith(_ERROR_PREFIXES) or _EXCEPTION_NAME.match(text) is not None


def tool_failure(result: ToolResult) -> str | None:
    """What a failed tool reported, or None when its result does not read as a failure.

    Chat Completions and the Responses API have no field for a failed tool, so every framework writes the failure
    into the result text. Three signals are read: Anthropic's ``is_error`` flag, which LangChain also sets on that
    API, a JSON object that reports failure through a common field, and a text part that opens the way AgentScope
    and LangGraph word an error or with the name of an exception class.
    """
    texts: Final = tuple(text.strip() for text in _output_texts(result.output))
    whole: Final = "".join(texts)
    if result.flagged_as_error or any(_opens_as_error(text) for text in texts) or _says_failed(whole):
        return whole[:_MAX_FAILURE_CHARS] or "The tool reported an error"
    return None


def _is_model_turn(item: Mapping[str, object]) -> bool:
    return item.get("role") == "assistant" or item.get("type") in _RESPONSES_CALL_ITEMS


def _conversation(kwargs: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    prompt: Final = kwargs.get("input")
    if isinstance(prompt, str):
        return ({"role": "user", "content": prompt},)
    return _mappings(kwargs.get("messages")) or _mappings(prompt)


def _text(item: Mapping[str, object]) -> str:
    content: Final = item.get("content")
    if isinstance(content, str):
        return content
    return "".join(text for text in (block.get("text") for block in _mappings(content)) if isinstance(text, str))


def _is_context_block(text: str) -> bool:
    """A part that is nothing but one XML-like element, the way callers wrap context they add around the question."""
    return _WRAPPED_CONTEXT.fullmatch(text.strip()) is not None


def _texts(item: Mapping[str, object]) -> tuple[str, ...]:
    content: Final = item.get("content")
    parts: Final = (content,) if isinstance(content, str) else (block.get("text") for block in _mappings(content))
    stripped: Final = tuple(part.strip() for part in parts if isinstance(part, str))
    return tuple(text for text in stripped if text)


def _without_context(texts: Sequence[str]) -> tuple[str, ...]:
    return tuple(text for text in texts if not _is_context_block(text))


def user_question(kwargs: Mapping[str, object]) -> str | None:
    """What the user last said in this request, without the context the caller wrapped around or sent after it."""
    user_turns: Final = tuple(_texts(item) for item in _conversation(kwargs) if item.get("role") == "user")
    said: Final = tuple(texts for texts in user_turns if texts)
    spoken: Final = tuple(own for own in (_without_context(texts) for texts in said) if own)
    chosen: Final = spoken[-1] if spoken else said[-1] if said else ()
    return "\n\n".join(chosen) or None


def _anchor(items: Sequence[Mapping[str, object]], first_call: ToolCall) -> str:
    model_turns: Final = tuple(index for index, item in enumerate(items) if _is_model_turn(item))
    opening: Final = items[: model_turns[0]] if model_turns else items
    lines: Final = (*(f"{item.get('role')}:{_text(item)}" for item in opening), first_call.id)
    return sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _calls(items: Sequence[Mapping[str, object]]) -> tuple[ToolCall, ...]:
    return tuple(call for item in items for call in _calls_in(item))  # comprehension-ok: flattening one level


def new_tool_exchanges(kwargs: Mapping[str, object]) -> tuple[ToolExchange, ...]:
    """The tool results this request delivers for the first time, each paired with the call that asked for it.

    Everything before the model's latest turn was already reported by the request that first carried it.
    """
    items: Final = _conversation(kwargs)
    model_turns: Final = tuple(index for index, item in enumerate(items) if _is_model_turn(item))
    if not model_turns:
        return ()
    calls: Final = {call.id: call for call in _calls(items)}
    fresh: Final = items[model_turns[-1] + 1 :]
    results: Final = tuple(result for item in fresh for result in _results_in(item))  # comprehension-ok: flattening
    return tuple(
        ToolExchange(
            call=calls.get(result.call_id, ToolCall(id=result.call_id, name=None, arguments=None)),
            output=result.output,
            failure=tool_failure(result),
        )
        for result in results
    )


def _field(source: object, key: str) -> object:
    mapping: Final = as_str_mapping(source)
    return mapping.get(key) if mapping is not None else getattr(source, key, None)


def _response_items(response_obj: object) -> tuple[Mapping[str, object], ...]:
    """Only the parts of a reply that can hold a tool call, so an embedding or image payload is never copied."""
    messages: Final = tuple(
        message
        for message in (as_str_mapping(choice.get("message")) for choice in _mappings(_field(response_obj, "choices")))
        if message is not None
    )
    return (*messages, *_mappings(_field(response_obj, "output")), {"content": _field(response_obj, "content")})


def handed_out_tool_calls(response_obj: object) -> tuple[ToolCall, ...]:
    """The tool calls a model reply asks the caller to run."""
    return _calls(_response_items(response_obj))


def tool_chain(kwargs: Mapping[str, object], response_obj: object) -> ToolChain | None:
    """Which agent loop this model call belongs to, or None when no tool has been called yet."""
    items: Final = _conversation(kwargs)
    requested: Final = _calls(items)
    if requested:
        return ToolChain(anchor=_anchor(items, requested[0]), continued=True)
    answered: Final = handed_out_tool_calls(response_obj)
    if answered:
        return ToolChain(anchor=_anchor(items, answered[0]), continued=False)
    return None
