from datetime import UTC, datetime, timedelta

import pytest

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.integrations.langfuse.tool_timing import remember_handed_out, tool_window

_HANDED_OUT = datetime(2026, 1, 5, 9, 30, 0, tzinfo=UTC)


@pytest.mark.parametrize("handed_out", [_HANDED_OUT, _HANDED_OUT.replace(tzinfo=None)], ids=["aware", "naive"])
def test_tool_lasts_from_its_call_leaving_to_its_result_arriving(handed_out: datetime):
    store = InMemoryCache()
    delivered_at = handed_out + timedelta(seconds=2.5)
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_1", "call_2"), at=handed_out)

    windows = tuple(
        tool_window(store=store, trace_id="trace-a", call_id=call_id, delivered_at=delivered_at)
        for call_id in ("call_1", "call_2")
    )

    assert windows == ((handed_out, delivered_at), (handed_out, delivered_at))


@pytest.mark.parametrize(
    "trace_id, call_id, delivered_at",
    [
        ("trace-b", "call_1", _HANDED_OUT + timedelta(seconds=4)),
        ("trace-a", "call_9", _HANDED_OUT + timedelta(seconds=4)),
        ("trace-a", "call_1", _HANDED_OUT - timedelta(seconds=4)),
    ],
    ids=["another trace reusing the call id", "a call never handed out", "a result delivered before the call left"],
)
def test_tool_has_no_duration_without_a_matching_earlier_hand_out(trace_id: str, call_id: str, delivered_at: datetime):
    store = InMemoryCache()
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_1",), at=_HANDED_OUT)

    window = tool_window(store=store, trace_id=trace_id, call_id=call_id, delivered_at=delivered_at)

    assert window == (delivered_at, delivered_at)


def test_a_retried_delivery_keeps_the_window_of_the_first_delivery():
    store = InMemoryCache()
    first_delivery = _HANDED_OUT + timedelta(seconds=2)
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_1",), at=_HANDED_OUT)
    tool_window(store=store, trace_id="trace-a", call_id="call_1", delivered_at=first_delivery)

    retried = tool_window(
        store=store, trace_id="trace-a", call_id="call_1", delivered_at=_HANDED_OUT + timedelta(seconds=60)
    )

    assert retried == (_HANDED_OUT, first_delivery)


def test_a_reused_call_id_is_timed_from_its_latest_hand_out():
    store = InMemoryCache()
    second_hand_out = _HANDED_OUT + timedelta(seconds=10)
    second_delivery = _HANDED_OUT + timedelta(seconds=11)
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_0",), at=_HANDED_OUT)
    tool_window(store=store, trace_id="trace-a", call_id="call_0", delivered_at=_HANDED_OUT + timedelta(seconds=3))
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_0",), at=second_hand_out)

    window = tool_window(store=store, trace_id="trace-a", call_id="call_0", delivered_at=second_delivery)

    assert window == (second_hand_out, second_delivery)


def test_a_subject_keeps_the_earliest_moment_it_was_seen_in_its_trace():
    from litellm.integrations.langfuse.tool_timing import first_seen_at

    store = InMemoryCache()
    later = _HANDED_OUT + timedelta(seconds=30)

    seen = tuple(
        first_seen_at(store=store, trace_id=trace_id, subject="agent:Planner", at=at)
        for trace_id, at in (("trace-a", _HANDED_OUT), ("trace-a", later), ("trace-b", later))
    )

    assert seen == (_HANDED_OUT, _HANDED_OUT, later)


_DELIVERED = _HANDED_OUT + timedelta(seconds=9)


def test_reported_tools_keep_their_own_durations_and_gaps_on_the_gateway_clock():
    from litellm.integrations.langfuse.tool_timing import reported_timings, reported_windows

    caller_clock_ms = 1_000_000_000_000.0
    timings = reported_timings(
        {
            "call_a": [caller_clock_ms, caller_clock_ms + 2000],
            "call_b": [caller_clock_ms + 2000, caller_clock_ms + 5000],
            "call_c": 1500,
            "call_other_request": [caller_clock_ms, caller_clock_ms + 1],
        },
        ("call_a", "call_b", "call_c", "call_not_reported"),
    )

    windows = reported_windows(handed_out_at=_HANDED_OUT, delivered_at=_DELIVERED, timings=timings)

    assert dict(windows) == {
        "call_a": (_HANDED_OUT, _HANDED_OUT + timedelta(seconds=2)),
        "call_b": (_HANDED_OUT + timedelta(seconds=2), _HANDED_OUT + timedelta(seconds=5)),
        "call_c": (_HANDED_OUT, _HANDED_OUT + timedelta(seconds=1.5)),
    }


def test_reported_tools_end_at_delivery_when_the_call_was_never_seen_leaving():
    from litellm.integrations.langfuse.tool_timing import reported_timings, reported_windows

    timings = reported_timings({"call_a": [5000, 7000], "call_b": [6000, 9000]}, ("call_a", "call_b"))

    windows = reported_windows(handed_out_at=None, delivered_at=_DELIVERED, timings=timings)

    assert dict(windows) == {
        "call_a": (_DELIVERED - timedelta(seconds=4), _DELIVERED - timedelta(seconds=2)),
        "call_b": (_DELIVERED - timedelta(seconds=3), _DELIVERED),
    }


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "call_a=1200",
        ["call_a", 1200],
        {"call_a": "1200"},
        {"call_a": True},
        {"call_a": -5},
        {"call_a": float("nan")},
        {"call_a": [2000, 1000]},
        {"call_a": [1000]},
        {"call_a": [1000, 2000, 3000]},
        {"call_a": [1000, "2000"]},
        {"call_a": 25 * 3600 * 1000},
        {"call_a": [0, 25 * 3600 * 1000]},
        {"call_a": {"start": 1, "end": 2}},
    ],
)
def test_malformed_reported_timings_are_ignored(raw: object):
    from litellm.integrations.langfuse.tool_timing import reported_timings

    assert dict(reported_timings(raw, ("call_a",))) == {}
