import json

import pytest

from litellm.integrations.langfuse.tool_calls import (
    ToolCall,
    ToolExchange,
    new_tool_exchanges,
    tool_chain,
    user_question,
)
from litellm.integrations.langfuse.tool_calls import ToolResult, tool_failure
from litellm.types.utils import EmbeddingResponse, ImageResponse, ModelResponse, RerankResponse, TranscriptionResponse

_CHAT_FIRST_CALL = {
    "role": "assistant",
    "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
        {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
    ],
}
_CHAT_SECOND_CALL = {
    "role": "assistant",
    "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "search", "arguments": '{"q": "x"}'}}],
}


def test_chat_completions_request_reports_only_results_after_the_latest_model_turn():
    kwargs = {
        "messages": [
            {"role": "user", "content": "weather?"},
            _CHAT_FIRST_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "call_2", "content": "noon"},
            _CHAT_SECOND_CALL,
            {"role": "tool", "tool_call_id": "call_3", "content": "found"},
        ]
    }

    assert new_tool_exchanges(kwargs) == (
        ToolExchange(call=ToolCall(id="call_3", name="search", arguments='{"q": "x"}'), output="found"),
    )


def test_chat_completions_request_reports_every_parallel_tool_result():
    kwargs = {
        "messages": [
            {"role": "user", "content": "weather?"},
            _CHAT_FIRST_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "call_2", "content": "noon"},
        ]
    }

    assert new_tool_exchanges(kwargs) == (
        ToolExchange(call=ToolCall(id="call_1", name="get_weather", arguments='{"city": "Paris"}'), output="sunny"),
        ToolExchange(call=ToolCall(id="call_2", name="get_time", arguments="{}"), output="noon"),
    )


def test_anthropic_messages_request_pairs_tool_result_blocks_with_tool_use_blocks():
    kwargs = {
        "messages": [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
        ]
    }

    assert new_tool_exchanges(kwargs) == (
        ToolExchange(call=ToolCall(id="toolu_1", name="get_weather", arguments={"city": "Paris"}), output="sunny"),
    )


def test_responses_api_request_pairs_function_call_outputs_with_function_calls():
    kwargs = {
        "input": [
            {"role": "user", "content": "weather?"},
            {"type": "function_call", "call_id": "fc_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
            {"type": "function_call_output", "call_id": "fc_1", "output": "sunny"},
        ]
    }

    assert new_tool_exchanges(kwargs) == (
        ToolExchange(call=ToolCall(id="fc_1", name="get_weather", arguments='{"city": "Paris"}'), output="sunny"),
    )


def test_tool_result_whose_call_was_trimmed_from_history_is_still_reported():
    kwargs = {
        "messages": [
            {"role": "assistant", "content": "earlier turn"},
            {"role": "tool", "tool_call_id": "call_9", "content": "late"},
        ]
    }

    assert new_tool_exchanges(kwargs) == (
        ToolExchange(call=ToolCall(id="call_9", name=None, arguments=None), output="late"),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"messages": None},
        {"messages": "redacted-by-litellm"},
        {"messages": [{"role": "user", "content": "hi"}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
        {"messages": [{"role": "user", "content": "hi"}, _CHAT_FIRST_CALL]},
    ],
)
def test_request_without_a_fresh_tool_result_reports_nothing(kwargs: dict[str, object]):
    assert new_tool_exchanges(kwargs) == ()


def test_first_model_call_of_a_loop_is_anchored_on_the_tool_call_in_its_response():
    response = ModelResponse(
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                }
            }
        ]
    )
    first_request = {"messages": [{"role": "user", "content": "weather?"}]}
    second_request = {
        "messages": [
            {"role": "user", "content": "weather?"},
            _CHAT_FIRST_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]
    }

    first = tool_chain(first_request, response)
    second = tool_chain(second_request, ModelResponse(choices=[{"message": {"role": "assistant", "content": "ok"}}]))

    assert first is not None and second is not None
    assert (first.continued, second.continued) == (False, True)
    assert first.anchor == second.anchor


def test_anthropic_loop_keeps_its_anchor_when_the_reply_is_resent_as_history():
    question = {
        "role": "user",
        "content": [{"type": "text", "text": "weather?", "cache_control": {"type": "ephemeral"}}],
    }
    tool_use = {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}
    follow_up = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
            {"role": "assistant", "content": [tool_use]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
        ]
    }

    first = tool_chain({"messages": [question]}, {"content": [tool_use]})
    second = tool_chain(follow_up, {"content": [{"type": "text", "text": "sunny"}]})

    assert first is not None and second is not None
    assert (first.continued, second.continued) == (False, True)
    assert first.anchor == second.anchor


def test_responses_api_loop_keeps_its_anchor_when_a_string_prompt_is_resent_as_a_message():
    function_call = {"type": "function_call", "call_id": "fc_1", "name": "get_weather", "arguments": "{}"}
    follow_up = {
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
            function_call,
            {"type": "function_call_output", "call_id": "fc_1", "output": "sunny"},
        ]
    }

    first = tool_chain({"input": "weather?"}, {"output": [function_call]})
    second = tool_chain(follow_up, {"output": []})

    assert first is not None and second is not None
    assert (first.continued, second.continued) == (False, True)
    assert first.anchor == second.anchor


def _loop_request(question: str, call_id: str) -> dict[str, object]:
    call = {"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    return {
        "messages": [
            {"role": "system", "content": "You are a helpful agent."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call_id, "content": "sunny"},
        ]
    }


def test_conversations_that_share_a_reused_tool_call_id_are_different_loops():
    paris = tool_chain(_loop_request("Weather in Paris?", "call_0"), None)
    tokyo = tool_chain(_loop_request("Weather in Tokyo?", "call_0"), None)

    assert paris is not None and tokyo is not None
    assert paris.anchor != tokyo.anchor


def test_the_same_question_asked_in_two_loops_is_told_apart_by_its_tool_call():
    first = tool_chain(_loop_request("Weather in Paris?", "call_a"), None)
    second = tool_chain(_loop_request("Weather in Paris?", "call_b"), None)

    assert first is not None and second is not None
    assert first.anchor != second.anchor


def test_conversation_without_tools_belongs_to_no_loop():
    request = {"messages": [{"role": "user", "content": "hi"}]}
    reply = ModelResponse(choices=[{"message": {"role": "assistant", "content": "hello"}}])

    assert tool_chain(request, reply) is None
    assert tool_chain(request, None) is None


def test_responses_api_custom_tool_calls_are_paired_with_their_outputs():
    kwargs = {
        "input": [
            {"role": "user", "content": "run it"},
            {"type": "custom_tool_call", "call_id": "ctc_1", "name": "shell", "input": "ls"},
            {"type": "custom_tool_call_output", "call_id": "ctc_1", "output": "a.txt"},
        ]
    }

    assert new_tool_exchanges(kwargs) == (
        ToolExchange(call=ToolCall(id="ctc_1", name="shell", arguments="ls"), output="a.txt"),
    )


@pytest.mark.parametrize(
    "kwargs, response",
    [
        ({"input": ["first text", "second text"]}, EmbeddingResponse(data=[{"embedding": [0.1, 0.2], "index": 0}])),
        ({"input": "one text"}, EmbeddingResponse(data=[{"embedding": [0.1, 0.2], "index": 0}])),
        ({"input": [[1, 2, 3]]}, EmbeddingResponse(data=[{"embedding": [0.1, 0.2], "index": 0}])),
        ({"query": "q", "documents": ["a", "b"]}, RerankResponse(results=[{"index": 0, "relevance_score": 0.9}])),
        ({"file": b"audio"}, TranscriptionResponse(text="hello")),
        ({"prompt": "a cat"}, ImageResponse(data=[{"b64_json": "aGk="}])),
        ({"input": "read this aloud"}, b"audio-bytes"),
    ],
)
def test_calls_that_cannot_use_tools_report_nothing_and_join_no_loop(kwargs: dict[str, object], response: object):
    assert new_tool_exchanges(kwargs) == ()
    assert tool_chain(kwargs, response) is None


def test_image_content_in_a_chat_request_does_not_hide_the_tool_result():
    kwargs = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
                ],
            },
            _CHAT_SECOND_CALL,
            {"role": "tool", "tool_call_id": "call_3", "content": [{"type": "text", "text": "a cat"}]},
        ]
    }

    assert new_tool_exchanges(kwargs) == (
        ToolExchange(
            call=ToolCall(id="call_3", name="search", arguments='{"q": "x"}'),
            output=[{"type": "text", "text": "a cat"}],
        ),
    )


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": " Hi "}]}, "Hi"),
        (
            {
                "messages": [
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "<turn_context>\ndate: today\n</turn_context>"},
                            {"type": "text", "text": "Weather in Paris?"},
                            {"type": "text", "text": "[addendum] reply in English"},
                        ],
                    },
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "function": {"name": "w"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ]
            },
            "Weather in Paris?\n\n[addendum] reply in English",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": "Weather in Paris?"},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "w", "input": {}}]},
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}],
                    },
                ]
            },
            "Weather in Paris?",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "<ctx>only context</ctx>"}]}]},
            "<ctx>only context</ctx>",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Weather in Paris?"}]},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "<system-reminder>note:\n<timezone>UTC</timezone>\n</system-reminder>",
                            }
                        ],
                    },
                ]
            },
            "Weather in Paris?",
        ),
        (
            {"messages": [{"role": "user", "content": "Weather?"}, {"role": "user", "content": "<ctx>x</ctx>"}]},
            "Weather?",
        ),
        ({"input": "Weather in Paris?"}, "Weather in Paris?"),
        (
            {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Weather in Paris?"}]}]},
            "Weather in Paris?",
        ),
        ({"input": ["text to embed"]}, None),
        ({"messages": [{"role": "system", "content": "Be brief."}]}, None),
    ],
    ids=[
        "plain text",
        "context blocks around the question, with a tool loop after it",
        "anthropic tool result is not the question",
        "a message that is only a context block is kept",
        "a reminder the framework sends as its own user message",
        "a context block sent as a plain string",
        "responses api string",
        "responses api parts",
        "embedding input",
        "no user message",
    ],
)
def test_user_question_is_what_the_user_last_said_without_wrapped_context(
    kwargs: dict[str, object], expected: str | None
):
    assert user_question(kwargs) == expected


@pytest.mark.parametrize(
    "result, expected",
    [
        (
            ToolResult(call_id="c", output="Error: page fetch failed: 403 Forbidden"),
            "Error: page fetch failed: 403 Forbidden",
        ),
        (
            ToolResult(call_id="c", output=[{"type": "text", "text": "Error: parent block not found"}]),
            "Error: parent block not found",
        ),
        (
            ToolResult(call_id="c", output='{"success": false, "error": "user not found"}'),
            '{"success": false, "error": "user not found"}',
        ),
        (
            ToolResult(
                call_id="c", output=[{"type": "text", "text": json.dumps('{"success":false,"message":"boom"}')}]
            ),
            json.dumps('{"success":false,"message":"boom"}'),
        ),
        (ToolResult(call_id="c", output="[ERROR] sandbox is not ready"), "[ERROR] sandbox is not ready"),
        (
            ToolResult(
                call_id="c",
                output=[{"type": "text", "text": "partial rows"}, {"type": "text", "text": "[ERROR] cut off"}],
            ),
            "partial rows[ERROR] cut off",
        ),
        (ToolResult(call_id="c", output="quota exceeded", flagged_as_error=True), "quota exceeded"),
        (ToolResult(call_id="c", output=None, flagged_as_error=True), "The tool reported an error"),
        (ToolResult(call_id="c", output="Error: " + "x" * 600), "Error: " + "x" * 493),
        (ToolResult(call_id="c", output="sunny, 21C"), None),
        (ToolResult(call_id="c", output="No errors found in the log. Error: appears mid text"), None),
        (ToolResult(call_id="c", output="Errors: 0, warnings: 2"), None),
        (ToolResult(call_id="c", output='{"error": null, "rows": 3}'), None),
        (ToolResult(call_id="c", output='{"error": "", "status": "ok"}'), None),
        (ToolResult(call_id="c", output='{"status": "completed", "failed": false}'), None),
        (ToolResult(call_id="c", output="ErrorBoundary: a React component that catches errors"), None),
        (ToolResult(call_id="c", output="Exceptional weather today"), None),
        (ToolResult(call_id="c", output='{"success": true, "error": null}'), None),
        (ToolResult(call_id="c", output='{"success": "false"}'), None),
        (ToolResult(call_id="c", output="[1, 2, 3]"), None),
        (ToolResult(call_id="c", output=None), None),
    ],
    ids=[
        "framework error text",
        "framework error in a content block",
        "json success false",
        "json success false encoded as a string again",
        "bracketed error marker",
        "error marker on a later text part",
        "anthropic is_error flag",
        "flag without any text",
        "long error is cut",
        "ordinary result",
        "the word error later in the text",
        "a count of errors is not an error message",
        "json with a null error",
        "json with an empty error",
        "json that reports completion",
        "a name that only starts with the word error",
        "a word that only starts like exception",
        "json success true",
        "success as a string is not a failure",
        "json that is not an object",
        "no output",
    ],
)
def test_tool_failure_reads_the_ways_a_tool_reports_an_error(result: ToolResult, expected: str | None):
    assert tool_failure(result) == expected


def test_new_tool_exchanges_carry_the_anthropic_error_flag_only_for_the_flagged_result():
    kwargs = {
        "messages": [
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "Rome"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "upstream timed out",
                        "is_error": True,
                    },
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "sunny"},
                ],
            },
        ]
    }

    failures = {exchange.call.id: exchange.failure for exchange in new_tool_exchanges(kwargs)}

    assert failures == {"toolu_1": "upstream timed out", "toolu_2": None}


@pytest.mark.parametrize(
    "output",
    [
        "Error: ValueError('city is required')\n Please fix your mistakes.",
        "Error: get_wether is not a valid tool, try one of [get_weather].",
        "Error executing tool 'get_weather' with kwargs {'city': 1} with error:\n boom\n Please fix the error and try again.",
        "Error invoking tool 'get_weather' with kwargs {} with error:\n city: Field required\n Please fix the error and try again.",
        "Tool input validation error",
        "Error: Tool not found: get_wether",
        "Error: Tool execution failed: Tool execution timeout after PT30S",
        "[ERROR] sandbox is not ready",
        "ToolNotFoundError: The tool named 'get_wether' doesn't exist.",
        "ValidationError: Structured output does not match the schema",
        "Error occurred when calling MCP tool: connection closed",
        "Command failed: ls /nope\nError: No such file or directory",
        "java.lang.IllegalStateException: session closed",
        "ERROR: quota exceeded",
        "error: quota exceeded",
        "Error executing tool get_weather: boom",
        "Exception: connection reset",
        "Traceback (most recent call last):\n  File ...",
        "An error occurred while running the tool. Please try again. Error: boom",
        "Tool execution failed: timeout",
        "Failed to fetch https://example.com",
        "错误：用户不存在",
        '{"ok": false}',
        '{"isError": true, "content": []}',
        '{"is_error": true}',
        '{"status": "Error", "detail": "boom"}',
        '{"error": "user not found"}',
        '{"error": {"code": -32000, "message": "boom"}}',
        '{"error": true}',
    ],
)
def test_tool_failure_reads_the_openings_and_fields_any_framework_uses(output: str):
    assert tool_failure(ToolResult(call_id="c", output=output)) == output
