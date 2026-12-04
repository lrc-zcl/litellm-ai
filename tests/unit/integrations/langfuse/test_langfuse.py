import asyncio
import json
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx
import pytest
import respx
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue
from pydantic import TypeAdapter

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.langfuse.langfuse import LangFuseLogger, _chat_usage, _extract_cache_read_input_tokens
from litellm.integrations.langfuse.langfuse_prompt_management import langfuse_client_init
from litellm.integrations.langfuse.langfuse_sdk import (
    flush_langfuse_tracing,
    resolve_observation_id,
    resolve_trace_id,
)
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.litellm_logging import DynamicLoggingCache as LegacyDynamicLoggingCache
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.thread_pool_executor import MAX_THREADS, executor
from litellm.llms.custom_httpx.http_handler import HTTPHandler

_EXPORT_URL: Final = "https://langfuse.unit/api/public/otel/v1/traces"
_VOLATILE_ATTRIBUTES: Final = frozenset(
    {
        "langfuse.observation.completion_start_time",
        "langfuse.observation.metadata.applied_guardrails",
        "langfuse.observation.metadata.cache_hit",
        "langfuse.observation.metadata.hidden_params",
        "langfuse.observation.metadata.litellm_call_id",
        "langfuse.observation.metadata.litellm_response_cost",
        "langfuse.observation.metadata.requester_metadata",
        "langfuse.observation.metadata.response_id",
        "langfuse.observation.metadata.usage_object",
    }
)


def _decode_attribute(value: AnyValue) -> object:
    match value.WhichOneof("value"):
        case "string_value":
            try:
                return json.loads(value.string_value)
            except json.JSONDecodeError:
                return value.string_value
        case "bool_value":
            return value.bool_value
        case "int_value":
            return value.int_value
        case "double_value":
            return value.double_value
        case "array_value":
            return [_decode_attribute(item) for item in value.array_value.values]
        case _:
            return None


def _exported_spans(route: respx.Route) -> tuple[dict[str, object], ...]:
    exported: Final = tuple(ExportTraceServiceRequest.FromString(call.request.content) for call in route.calls)
    return tuple(
        {
            "trace_id": span.trace_id.hex(),
            "span_id": span.span_id.hex(),
            "parent_span_id": span.parent_span_id.hex() or None,
            "name": span.name,
            "start": span.start_time_unix_nano,
            "end": span.end_time_unix_nano,
            "attributes": {attribute.key: _decode_attribute(attribute.value) for attribute in span.attributes},
        }
        for request in exported
        for resource in request.resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    )


def _comparable(span: Mapping[str, object]) -> dict[str, object]:
    attributes: Final = TypeAdapter(dict[str, object]).validate_python(span["attributes"])
    return {
        "name": span["name"],
        "parent_span_id": span["parent_span_id"],
        "attributes": {key: value for key, value in sorted(attributes.items()) if key not in _VOLATILE_ATTRIBUTES},
    }


def _expected_generation(
    route: respx.Route, fixture_name: str, trace_id: str, cost_total: float | None = None
) -> dict[str, object]:
    otel_trace_id: Final = resolve_trace_id(trace_id)
    generations: Final = tuple(
        span
        for span in _exported_spans(route)
        if span["trace_id"] == otel_trace_id
        and TypeAdapter(dict[str, object]).validate_python(span["attributes"]).get("langfuse.observation.type")
        == "generation"
    )
    assert len(generations) == 1
    expected_path: Final = Path(__file__).with_name("langfuse_expected_request_body") / fixture_name
    fixture: Final = TypeAdapter(dict[str, object]).validate_python(json.loads(expected_path.read_text()))
    fixture_attributes: Final = TypeAdapter(dict[str, object]).validate_python(fixture["attributes"])
    priced_attributes: Final = (
        fixture_attributes
        if cost_total is None
        else {**fixture_attributes, "langfuse.observation.cost_details": {"total": cost_total}}
    )
    expected: Final = {**fixture, "attributes": priced_attributes}
    actual: Final = _comparable(generations[0])
    expected_comparable: Final = _comparable(expected)
    assert actual == expected_comparable, json.dumps(
        {"actual": actual, "expected": expected_comparable}, indent=2, sort_keys=True
    )
    return actual


def _drain_logging_executor() -> None:
    workers: Final = MAX_THREADS
    gate: Final = threading.Barrier(workers + 1)
    futures: Final = tuple(executor.submit(gate.wait) for _ in range(workers))
    gate.wait()
    for future in futures:
        future.result()


async def _flush_langfuse() -> None:
    loop: Final = asyncio.get_running_loop()
    scheduled_callbacks: Final[asyncio.Future[None]] = loop.create_future()
    loop.call_soon(scheduled_callbacks.set_result, None)
    await scheduled_callbacks
    await GLOBAL_LOGGING_WORKER.flush()
    _drain_logging_executor()
    assert flush_langfuse_tracing()


@pytest.fixture
def langfuse_export(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> Iterator[tuple[respx.Route, str]]:
    trace_id: Final = f"litellm-migration-{uuid4()}"
    route: Final = respx_mock.post(_EXPORT_URL).respond(status_code=200)
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.unit")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", f"{trace_id}-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", f"{trace_id}-secret")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    http_client: Final = httpx.Client(transport=httpx.MockTransport(respx_mock.handler))
    client_cache.set_cache(
        key="httpx_client",
        value=HTTPHandler(client=http_client),
        litellm_owned_client=False,
    )
    monkeypatch.setattr(litellm, "success_callback", ["langfuse"])
    monkeypatch.setattr(litellm_logging, "langFuseLogger", None)
    monkeypatch.setattr(litellm_logging, "in_memory_dynamic_logger_cache", LegacyDynamicLoggingCache())
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    langfuse_client_init.cache_clear()
    yield route, trace_id
    logger: Final = litellm_logging.in_memory_dynamic_logger_cache.get_cache(credentials={}, service_name="langfuse")
    if isinstance(logger, LangFuseLogger):
        logger.stop()
    client_cache.flush_cache()
    http_client.close()


@pytest.mark.asyncio
async def test_langfuse_logging_completion(langfuse_export: tuple[respx.Route, str]) -> None:
    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_logging_completion_with_tags(langfuse_export: tuple[respx.Route, str]) -> None:
    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={"trace_id": trace_id, "tags": ["test_tag", "test_tag_2"]},
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion_with_tags.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_logging_completion_with_tags_stream(langfuse_export: tuple[respx.Route, str]) -> None:
    route, trace_id = langfuse_export
    response: Final = await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={"trace_id": trace_id, "tags": ["test_tag_stream", "test_tag_2_stream"]},
        stream=True,
    )
    chunks: Final = tuple([chunk async for chunk in response])
    assert chunks
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion_with_tags_stream.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_generation_id_metadata_names_the_exported_observation(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={"trace_id": trace_id, "generation_id": "my-generation"},
    )
    await _flush_langfuse()
    generation: Final = next(span for span in _exported_spans(route) if span["trace_id"] == resolve_trace_id(trace_id))
    assert generation["span_id"] == resolve_observation_id("my-generation")
    _expected_generation(route, "completion.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_generation_is_named_after_the_model_for_a_key_with_an_alias(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={"trace_id": trace_id, "user_api_key_alias": "team-a-key"},
    )
    await _flush_langfuse()
    generation: Final = next(span for span in _exported_spans(route) if span["trace_id"] == resolve_trace_id(trace_id))
    assert generation["name"] == "gpt-3.5-turbo"


@pytest.mark.asyncio
async def test_langfuse_logging_completion_with_langfuse_metadata(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={
            "trace_id": trace_id,
            "tags": ["test_tag", "test_tag_2"],
            "generation_name": "test_generation_name",
            "parent_observation_id": "test_parent_observation_id",
            "version": "test_version",
            "trace_user_id": "test_user_id",
            "session_id": "test_session_id",
            "trace_name": "test_trace_name",
            "trace_metadata": {"test_key": "test_value"},
            "trace_version": "test_trace_version",
            "trace_release": "test_trace_release",
        },
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion_with_langfuse_metadata.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_logging_with_non_serializable_metadata(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    from pydantic import BaseModel, ConfigDict

    class UserPreferences(BaseModel):
        model_config = ConfigDict(frozen=True)
        favorite_colors: frozenset[str]
        settings: dict[str, object]

    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={
            "user_prefs": UserPreferences(favorite_colors=frozenset({"red", "blue"}), settings={"theme": "dark"}),
            "nested_set": {"inner_set": frozenset({1, 2, 3})},
            "trace_id": trace_id,
        },
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion_with_complex_metadata.json", trace_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "fixture_name"),
    [
        ({"a": 1, "b": 2, "c": 3}, "simple_metadata.json"),
        ({"a": {"nested_a": 1}, "b": {"nested_b": 2}}, "nested_metadata.json"),
        ({"a": [1, 2, 3], "b": {4, 5, 6}}, "simple_metadata2.json"),
        ({"a": (1, 2), "b": frozenset({3, 4}), "c": {"d": [5, 6]}}, "simple_metadata3.json"),
        ({"lock": threading.Lock()}, "metadata_with_lock.json"),
        ({"func": lambda x: x + 1}, "metadata_with_function.json"),
        (
            {
                "int": 42,
                "str": "hello",
                "list": [1, 2, 3],
                "set": {4, 5},
                "dict": {"nested": "value"},
                "non_copyable": threading.Lock(),
                "function": print,
            },
            "complex_metadata.json",
        ),
        ({"list": ["list", "not", "a", "dict"]}, "complex_metadata_2.json"),
        ({}, "empty_metadata.json"),
    ],
)
async def test_langfuse_logging_with_various_metadata_types(
    langfuse_export: tuple[respx.Route, str], metadata: dict[str, object], fixture_name: str
) -> None:
    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hello! How can I assist you today?",
        metadata={**metadata, "trace_id": trace_id},
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, fixture_name, trace_id)


@pytest.mark.asyncio
async def test_langfuse_logging_completion_with_malformed_llm_response(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    response: Final = litellm.ModelResponse(
        choices=[],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        model="gpt-3.5-turbo",
        object="chat.completion",
        created=1723081200,
    ).model_dump()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response=response,
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion_with_no_choices.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_logging_completion_with_bedrock_llm_response(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    profile: Final = litellm.get_model_info(
        model="us.anthropic.claude-haiku-4-5-20251001-v1:0", custom_llm_provider="bedrock"
    )
    input_rate: Final = profile["input_cost_per_token"]
    output_rate: Final = profile["output_cost_per_token"]
    assert isinstance(input_rate, float) and isinstance(output_rate, float)
    response: Final = litellm.ModelResponse(
        choices=[],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        object="chat.completion",
        created=1723081200,
    ).model_dump()
    await litellm.acompletion(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response=response,
        metadata={"trace_id": trace_id},
        aws_access_key_id="fake-key",
        aws_secret_access_key="fake-key",
        aws_region="us-east-1",
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(
        route, "completion_with_bedrock_call.json", trace_id, cost_total=10 * input_rate + 10 * output_rate
    )


@pytest.mark.asyncio
async def test_langfuse_logging_completion_with_vertex_llm_response(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    response: Final = litellm.ModelResponse(
        choices=[],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        model="vertex/gemini-3-flash-preview",
        object="chat.completion",
        created=1723081200,
    ).model_dump()
    await litellm.acompletion(
        model="vertex_ai/gemini-3-flash-preview",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response=response,
        metadata={"trace_id": trace_id},
        vertex_credentials="my-mock-credentials",
        api_key="my-mock-credentials-2",
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion_with_vertex_call.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_logging_vllm_embedding(
    langfuse_export: tuple[respx.Route, str], respx_mock: respx.MockRouter
) -> None:
    route, trace_id = langfuse_export
    embedding_url: Final = "http://my-fake-vllm.com/v1/embeddings"
    upstream: Final = respx_mock.post(embedding_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                "model": "BAAI/bge-small-en-v1.5",
                "usage": {"prompt_tokens": 10, "total_tokens": 10},
            },
        )
    )
    await litellm.aembedding(
        model="hosted_vllm/BAAI/bge-small-en-v1.5",
        input=["Hello from litellm!"],
        api_base="http://my-fake-vllm.com/v1",
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()
    assert upstream.call_count == 1
    expected_path: Final = Path(__file__).with_name("langfuse_expected_request_body") / "embedding_with_vllm.json"
    assert TypeAdapter(dict[str, object]).validate_json(upstream.calls.last.request.content) == json.loads(
        expected_path.read_text()
    )
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_langfuse_logging_with_router(langfuse_export: tuple[respx.Route, str]) -> None:
    route, trace_id = langfuse_export
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "mock_response": "Hello! How can I assist you today?",
                    "api_key": "test_api_key",
                },
            }
        ]
    )
    await router.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response=litellm.ModelResponse(
            choices=[],
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            model="gpt-3.5-turbo",
            object="chat.completion",
            created=1723081200,
        ).model_dump(),
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()
    assert route.call_count == 1
    _expected_generation(route, "completion_with_router.json", trace_id)


@pytest.mark.asyncio
async def test_langfuse_e2e_sync(langfuse_export: tuple[respx.Route, str]) -> None:
    route, trace_id = langfuse_export
    litellm.completion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "sync callback route"}],
        mock_response="Hello from litellm",
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()
    assert route.call_count == 1
    assert str(route.calls[0].request.url).endswith("/api/public/otel/v1/traces")
    assert _exported_spans(route)


def test_langfuse_chat_usage_keeps_cache_token_reads() -> None:
    usage: Final = litellm.Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12, cache_read_input_tokens=4)
    assert _chat_usage(usage) is usage
    assert _extract_cache_read_input_tokens(usage) == 4
    converted: Final = _chat_usage({"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})
    assert isinstance(converted, litellm.Usage)
    assert converted.get("cache_creation_input_tokens") in (None, 0)


def _attributes(span: Mapping[str, object]) -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_python(span["attributes"])


def _spans_of_type(route: respx.Route, observation_type: str) -> tuple[dict[str, object], ...]:
    return tuple(
        span
        for span in _exported_spans(route)
        if _attributes(span).get("langfuse.observation.type") == observation_type
    )


def _weather_tool_call() -> dict[str, object]:
    return {
        "id": f"call_{uuid4().hex}",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }


@pytest.mark.asyncio
async def test_langfuse_agent_loop_lands_in_one_trace_with_the_tool_the_caller_ran(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, _ = langfuse_export
    tool_call: Final = _weather_tool_call()
    question: Final = {"role": "user", "content": "Weather in Paris?"}
    await litellm.acompletion(model="gpt-3.5-turbo", messages=[question], mock_tool_calls=[tool_call])
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[
            question,
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": tool_call["id"], "content": "sunny, 21C"},
        ],
        mock_response="It is sunny in Paris.",
    )
    await _flush_langfuse()

    spans: Final = _exported_spans(route)
    generations: Final = _spans_of_type(route, "generation")
    tools: Final = _spans_of_type(route, "tool")
    assert len(generations) == 2
    assert len(tools) == 1
    assert len({span["trace_id"] for span in spans}) == 1

    roots: Final = tuple(span for span in spans if span["parent_span_id"] is None)
    assert len(roots) == 1
    assert _attributes(roots[0])["langfuse.observation.type"] == "generation"
    follow_up: Final = next(span for span in generations if span["parent_span_id"] is not None)
    assert "langfuse.trace.input" not in _attributes(follow_up)
    assert _attributes(follow_up)["langfuse.observation.output"]["content"] == "It is sunny in Paris."

    tool_attributes: Final = _attributes(tools[0])
    assert tools[0]["name"] == "get_weather"
    assert tool_attributes["langfuse.observation.input"] == {"city": "Paris"}
    assert tool_attributes["langfuse.observation.output"] == "sunny, 21C"
    assert tool_attributes["langfuse.observation.metadata.tool_call_id"] == tool_call["id"]


@pytest.mark.asyncio
async def test_langfuse_tool_run_lasts_from_the_reply_that_asked_for_it_to_the_request_that_answered_it(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, _ = langfuse_export
    tool_call: Final = _weather_tool_call()
    await litellm.acompletion(
        model="gpt-3.5-turbo", messages=[{"role": "user", "content": "Weather in Paris?"}], mock_tool_calls=[tool_call]
    )
    await _flush_langfuse()
    await litellm.acompletion(
        model="gpt-3.5-turbo", messages=_loop_follow_up("Weather in Paris?", tool_call), mock_response="It is sunny."
    )
    await _flush_langfuse()

    (tool,) = _spans_of_type(route, "tool")
    asked, answered = sorted(_spans_of_type(route, "generation"), key=lambda span: span["start"])
    rounding_ns: Final = 2_000
    assert tool["start"] == pytest.approx(asked["end"], abs=rounding_ns)
    assert tool["end"] == answered["start"]


@pytest.mark.asyncio
async def test_langfuse_separate_agent_loops_get_separate_traces(langfuse_export: tuple[respx.Route, str]) -> None:
    route, _ = langfuse_export
    question: Final = {"role": "user", "content": "Weather in Paris?"}
    await litellm.acompletion(model="gpt-3.5-turbo", messages=[question], mock_tool_calls=[_weather_tool_call()])
    await litellm.acompletion(model="gpt-3.5-turbo", messages=[question], mock_tool_calls=[_weather_tool_call()])
    await _flush_langfuse()

    assert len({span["trace_id"] for span in _spans_of_type(route, "generation")}) == 2


@pytest.mark.asyncio
async def test_langfuse_tool_run_joins_the_trace_the_caller_named(langfuse_export: tuple[respx.Route, str]) -> None:
    route, trace_id = langfuse_export
    tool_call: Final = _weather_tool_call()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": tool_call["id"], "content": "sunny, 21C"},
        ],
        mock_response="It is sunny in Paris.",
        metadata={"trace_id": trace_id, "mask_output": True},
    )
    await _flush_langfuse()

    tools: Final = _spans_of_type(route, "tool")
    assert len(tools) == 1
    assert {span["trace_id"] for span in _exported_spans(route)} == {resolve_trace_id(trace_id)}
    assert _attributes(tools[0])["langfuse.observation.input"] == {"city": "Paris"}
    assert _attributes(tools[0])["langfuse.observation.output"] == "redacted-by-litellm"


@pytest.mark.asyncio
async def test_langfuse_trace_the_caller_named_keeps_the_question_as_its_input_after_a_tool_run(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    tool_call: Final = _weather_tool_call()
    question: Final = "Weather in Paris?"
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": question}],
        mock_tool_calls=[tool_call],
        metadata={"trace_id": trace_id},
    )
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=_loop_follow_up(question, tool_call),
        mock_response="It is sunny in Paris.",
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()

    asked, answered = sorted(_spans_of_type(route, "generation"), key=lambda span: span["start"])
    assert asked["parent_span_id"] is None
    assert answered["parent_span_id"] is not None
    assert "langfuse.trace.input" not in _attributes(answered)
    assert _attributes(answered)["langfuse.trace.output"]["content"] == "It is sunny in Paris."


@pytest.mark.asyncio
async def test_langfuse_each_agent_of_a_trace_gets_one_node_holding_its_model_calls_and_tools(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    tool_call: Final = _weather_tool_call()
    question: Final = "Weather in Paris?"
    planner: Final = {"trace_id": trace_id, "agent_id": "Planner"}
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": question}],
        mock_tool_calls=[tool_call],
        metadata=planner,
    )
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=_loop_follow_up(question, tool_call),
        mock_response="It is sunny.",
        metadata=planner,
    )
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Summarize: it is sunny."}],
        mock_response="Sunny.",
        metadata={"trace_id": trace_id, "agent_id": "Writer"},
    )
    await _flush_langfuse()

    agents: Final = _spans_of_type(route, "agent")
    agent_ids: Final = {span["name"]: span["span_id"] for span in agents}
    assert set(agent_ids) == {"invoke_agent Planner", "invoke_agent Writer"}
    assert len({span["span_id"] for span in agents}) == 2
    assert {span["trace_id"] for span in _exported_spans(route)} == {resolve_trace_id(trace_id)}
    planner_start: Final = {span["start"] for span in agents if span["name"] == "invoke_agent Planner"}
    assert len(planner_start) == 1

    generations: Final = sorted(_spans_of_type(route, "generation"), key=lambda span: span["start"])
    trace_inputs: Final = tuple(_attributes(span).get("langfuse.trace.input") for span in generations)
    assert trace_inputs[0] == question
    assert trace_inputs[1:] == (None, None)

    children: Final = (*generations, *_spans_of_type(route, "tool"))
    by_parent: Final = sorted(
        (span["parent_span_id"], _attributes(span)["langfuse.observation.type"]) for span in children
    )
    assert by_parent == sorted(
        [
            (agent_ids["invoke_agent Planner"], "generation"),
            (agent_ids["invoke_agent Planner"], "generation"),
            (agent_ids["invoke_agent Planner"], "tool"),
            (agent_ids["invoke_agent Writer"], "generation"),
        ]
    )


def _loop_follow_up(question: str, tool_call: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": tool_call["id"], "content": "sunny, 21C"},
    ]


@pytest.mark.asyncio
async def test_langfuse_retried_request_reports_its_tool_run_under_one_observation_id(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, _ = langfuse_export
    messages: Final = _loop_follow_up("Weather in Paris?", _weather_tool_call())
    await litellm.acompletion(model="gpt-3.5-turbo", messages=messages, mock_response="It is sunny.")
    await litellm.acompletion(model="gpt-3.5-turbo", messages=messages, mock_response="It is sunny.")
    await _flush_langfuse()

    tools: Final = _spans_of_type(route, "tool")
    assert len(tools) == 2
    assert len({(span["trace_id"], span["span_id"]) for span in tools}) == 1


@pytest.mark.asyncio
async def test_langfuse_conversations_sharing_a_reused_tool_call_id_get_separate_traces(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, _ = langfuse_export
    reused: Final = {**_weather_tool_call(), "id": "call_0"}
    await litellm.acompletion(
        model="gpt-3.5-turbo", messages=_loop_follow_up("Weather in Paris?", reused), mock_response="It is sunny."
    )
    await litellm.acompletion(
        model="gpt-3.5-turbo", messages=_loop_follow_up("Weather in Tokyo?", reused), mock_response="It is sunny."
    )
    await _flush_langfuse()

    assert len({span["trace_id"] for span in _spans_of_type(route, "generation")}) == 2
    assert len({span["trace_id"] for span in _spans_of_type(route, "tool")}) == 2


@pytest.mark.asyncio
async def test_langfuse_trace_id_header_keeps_an_agent_loop_in_the_trace_the_caller_named(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=_loop_follow_up("Weather in Paris?", _weather_tool_call()),
        mock_response="It is sunny.",
        litellm_trace_id=trace_id,
        proxy_server_request={"headers": {"X-LiteLLM-Trace-Id": trace_id}},
    )
    await _flush_langfuse()

    assert {span["trace_id"] for span in _exported_spans(route)} == {resolve_trace_id(trace_id)}
    assert len(_spans_of_type(route, "tool")) == 1


@pytest.mark.asyncio
async def test_langfuse_marks_a_tool_run_that_reported_an_error(langfuse_export: tuple[respx.Route, str]) -> None:
    route, _ = langfuse_export
    failed: Final = _weather_tool_call()
    worked: Final = _weather_tool_call()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {"role": "assistant", "content": None, "tool_calls": [failed, worked]},
            {"role": "tool", "tool_call_id": failed["id"], "content": "Error: upstream timed out"},
            {"role": "tool", "tool_call_id": worked["id"], "content": "sunny, 21C"},
        ],
        mock_response="Rome is sunny. Paris is unknown.",
    )
    await _flush_langfuse()

    reported: Final = {
        _attributes(span)["langfuse.observation.metadata.tool_call_id"]: (
            _attributes(span).get("langfuse.observation.level"),
            _attributes(span).get("langfuse.observation.status_message"),
        )
        for span in _spans_of_type(route, "tool")
    }
    assert reported == {failed["id"]: ("ERROR", "Error: upstream timed out"), worked["id"]: (None, None)}


@pytest.mark.asyncio
async def test_langfuse_tools_asked_for_in_one_reply_hang_under_one_node_that_spans_their_shared_window(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    first: Final = _weather_tool_call()
    second: Final = _weather_tool_call()
    question: Final = {"role": "user", "content": "Weather in Paris and Rome?"}
    agent: Final = {"trace_id": trace_id, "agent_id": "Planner"}
    await litellm.acompletion(
        model="gpt-3.5-turbo", messages=[question], mock_tool_calls=[first, second], metadata=agent
    )
    await _flush_langfuse()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[
            question,
            {"role": "assistant", "content": None, "tool_calls": [first, second]},
            {"role": "tool", "tool_call_id": first["id"], "content": "rainy"},
            {"role": "tool", "tool_call_id": second["id"], "content": "sunny"},
        ],
        mock_response="Rainy and sunny.",
        metadata=agent,
    )
    await _flush_langfuse()

    (agent_node,) = {span["span_id"] for span in _spans_of_type(route, "agent")}
    (batch,) = tuple(span for span in _spans_of_type(route, "span") if span["name"] == "tools ×2")
    tools: Final = _spans_of_type(route, "tool")
    asked, answered = sorted(_spans_of_type(route, "generation"), key=lambda span: span["start"])
    assert batch["parent_span_id"] == agent_node
    assert [tool["parent_span_id"] for tool in tools] == [batch["span_id"], batch["span_id"]]
    assert batch["start"] == pytest.approx(asked["end"], abs=2_000)
    assert batch["end"] == answered["start"]
    assert {(tool["start"], tool["end"]) for tool in tools} == {(batch["start"], batch["end"])}
    assert _attributes(batch)["langfuse.observation.metadata.tool_calls"] == 2


@pytest.mark.asyncio
async def test_langfuse_a_single_tool_gets_no_wrapping_node(langfuse_export: tuple[respx.Route, str]) -> None:
    route, trace_id = langfuse_export
    tool_call: Final = _weather_tool_call()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=_loop_follow_up("Weather in Paris?", tool_call),
        mock_response="It is sunny.",
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()

    assert len(_spans_of_type(route, "tool")) == 1
    assert _spans_of_type(route, "span") == ()


@pytest.mark.asyncio
async def test_langfuse_tools_of_one_reply_get_the_durations_the_caller_reported(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    slow: Final = _weather_tool_call()
    fast: Final = _weather_tool_call()
    unreported: Final = _weather_tool_call()
    question: Final = {"role": "user", "content": "Weather in three cities?"}
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[question],
        mock_tool_calls=[slow, fast, unreported],
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[
            question,
            {"role": "assistant", "content": None, "tool_calls": [slow, fast, unreported]},
            {"role": "tool", "tool_call_id": slow["id"], "content": "rainy"},
            {"role": "tool", "tool_call_id": fast["id"], "content": "sunny"},
            {"role": "tool", "tool_call_id": unreported["id"], "content": "windy"},
        ],
        mock_response="Rainy, sunny, and windy.",
        metadata={
            "trace_id": trace_id,
            "tool_timings": [
                {"name": "get_weather", "start": 50_000, "end": 50_300},
                {"name": "get_weather", "start": 50_000, "end": 50_040},
            ],
        },
    )
    await _flush_langfuse()

    tools: Final = {
        _attributes(span)["langfuse.observation.metadata.tool_call_id"]: span for span in _spans_of_type(route, "tool")
    }
    asked, answered = sorted(_spans_of_type(route, "generation"), key=lambda span: span["start"])
    durations_ms: Final = {call_id: round((span["end"] - span["start"]) / 1_000_000) for call_id, span in tools.items()}
    assert (durations_ms[slow["id"]], durations_ms[fast["id"]]) == (300, 40)
    assert tools[slow["id"]]["start"] == pytest.approx(asked["end"], abs=2_000)
    assert tools[unreported["id"]]["end"] == answered["start"]
    assert {call_id: _attributes(span)["langfuse.observation.metadata.timing"] for call_id, span in tools.items()} == {
        slow["id"]: "reported by the caller",
        fast["id"]: "reported by the caller",
        unreported["id"]: "inferred by the gateway",
    }
    assert "langfuse.observation.metadata.tool_timings" not in _attributes(answered)


@pytest.mark.asyncio
async def test_langfuse_first_call_of_a_caller_named_trace_sets_its_input_even_when_it_delivers_tool_results(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    question: Final = "Weather in Paris?"
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=_loop_follow_up(question, _weather_tool_call()),
        mock_response="It is sunny in Paris.",
        metadata={"trace_id": trace_id},
    )
    await _flush_langfuse()

    (generation,) = _spans_of_type(route, "generation")
    assert _attributes(generation)["langfuse.trace.input"] == question


@pytest.mark.asyncio
async def test_langfuse_agent_node_carries_the_question_it_was_asked_and_its_latest_answer(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    tool_call: Final = _weather_tool_call()
    question: Final = "Weather in Paris?"
    agent: Final = {"trace_id": trace_id, "agent_id": "Planner"}
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": question}],
        mock_tool_calls=[tool_call],
        metadata=agent,
    )
    await _flush_langfuse()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[
            *_loop_follow_up(question, tool_call),
            {"role": "user", "content": "<system-reminder>now is noon</system-reminder> and reply briefly"},
        ],
        mock_response="It is sunny in Paris.",
        metadata=agent,
    )
    await _flush_langfuse()

    first, latest = sorted(_spans_of_type(route, "agent"), key=lambda span: span["end"])
    assert first["span_id"] == latest["span_id"]
    assert _attributes(first)["langfuse.observation.input"] == question
    assert _attributes(latest)["langfuse.observation.input"] == question
    assert _attributes(latest)["langfuse.observation.output"]["content"] == "It is sunny in Paris."


@pytest.mark.asyncio
async def test_langfuse_a_reply_that_asks_for_tools_does_not_become_the_output_of_the_trace_or_the_agent(
    langfuse_export: tuple[respx.Route, str],
) -> None:
    route, trace_id = langfuse_export
    tool_call: Final = _weather_tool_call()
    question: Final = "Weather in Paris?"
    agent: Final = {"trace_id": trace_id, "agent_id": "Planner"}
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": question}],
        mock_tool_calls=[tool_call],
        metadata=agent,
    )
    await _flush_langfuse()
    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=_loop_follow_up(question, tool_call),
        mock_response="It is sunny in Paris.",
        metadata=agent,
    )
    await _flush_langfuse()

    asked, answered = sorted(_spans_of_type(route, "generation"), key=lambda span: span["start"])
    assert "langfuse.trace.output" not in _attributes(asked)
    assert _attributes(answered)["langfuse.trace.output"]["content"] == "It is sunny in Paris."
    stepping, done = sorted(_spans_of_type(route, "agent"), key=lambda span: span["end"])
    assert "langfuse.observation.output" not in _attributes(stepping)
    assert _attributes(done)["langfuse.observation.output"]["content"] == "It is sunny in Paris."
