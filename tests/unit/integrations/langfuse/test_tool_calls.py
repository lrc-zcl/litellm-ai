import pytest

from litellm.integrations.langfuse.tool_calls import ToolCall, ToolChain, ToolExchange, new_tool_exchanges, tool_chain
from litellm.types.utils import ModelResponse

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
    assert tool_chain(kwargs, None) == ToolChain(anchor="toolu_1", continued=True)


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
    assert tool_chain(kwargs, None) == ToolChain(anchor="fc_1", continued=True)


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

    assert first == ToolChain(anchor="call_1", continued=False)
    assert second == ToolChain(anchor="call_1", continued=True)


def test_anthropic_and_responses_api_replies_anchor_a_loop():
    request = {"messages": [{"role": "user", "content": "weather?"}]}
    anthropic_reply = {"content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}]}
    responses_reply = {
        "output": [{"type": "function_call", "call_id": "fc_1", "name": "get_weather", "arguments": "{}"}]
    }

    assert tool_chain(request, anthropic_reply) == ToolChain(anchor="toolu_1", continued=False)
    assert tool_chain(request, responses_reply) == ToolChain(anchor="fc_1", continued=False)


def test_conversation_without_tools_belongs_to_no_loop():
    request = {"messages": [{"role": "user", "content": "hi"}]}
    reply = ModelResponse(choices=[{"message": {"role": "assistant", "content": "hello"}}])

    assert tool_chain(request, reply) is None
    assert tool_chain(request, None) is None
