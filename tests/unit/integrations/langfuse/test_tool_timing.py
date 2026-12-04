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
_CALLER_CLOCK_MS = 1_000_000_000_000.0


def _entry(name: str, start_s: float, end_s: float, **extra: object) -> dict[str, object]:
    return {"name": name, "start": _CALLER_CLOCK_MS + start_s * 1000, "end": _CALLER_CLOCK_MS + end_s * 1000, **extra}


def test_reported_tools_are_matched_by_name_in_the_order_they_ran_and_keep_their_gaps():
    from litellm.integrations.langfuse.tool_timing import reported_timings, reported_windows

    calls = (("call_1", "search"), ("call_2", "scrape"), ("call_3", "search"), ("call_4", "clock"))
    timings = reported_timings(
        [_entry("search", 0, 2), _entry("search", 2, 5), _entry("scrape", 5, 5.5), _entry("unknown_tool", 0, 1)],
        calls,
    )

    windows = reported_windows(handed_out_at=_HANDED_OUT, delivered_at=_DELIVERED, timings=timings)

    assert dict(windows) == {
        "call_1": (_HANDED_OUT, _HANDED_OUT + timedelta(seconds=2)),
        "call_3": (_HANDED_OUT + timedelta(seconds=2), _HANDED_OUT + timedelta(seconds=5)),
        "call_2": (_HANDED_OUT + timedelta(seconds=5), _HANDED_OUT + timedelta(seconds=5.5)),
    }


def test_a_reported_tool_that_names_its_call_id_goes_to_that_call_before_name_matching():
    from litellm.integrations.langfuse.tool_timing import reported_timings

    calls = (("call_1", "search"), ("call_2", "search"))
    timings = reported_timings([_entry("search", 0, 1), _entry("search", 1, 4, id="call_1")], calls)

    assert {call_id: timing.duration_ms for call_id, timing in timings.items()} == {"call_1": 3000, "call_2": 1000}


def test_reported_tools_end_at_delivery_when_the_call_was_never_seen_leaving():
    from litellm.integrations.langfuse.tool_timing import reported_timings, reported_windows

    timings = reported_timings([_entry("a", 5, 7), _entry("b", 6, 9)], (("call_a", "a"), ("call_b", "b")))

    windows = reported_windows(handed_out_at=None, delivered_at=_DELIVERED, timings=timings)

    assert dict(windows) == {
        "call_a": (_DELIVERED - timedelta(seconds=4), _DELIVERED - timedelta(seconds=2)),
        "call_b": (_DELIVERED - timedelta(seconds=3), _DELIVERED),
    }


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "search=1200",
        {"search": [1000, 2000]},
        [["search", 1000, 2000]],
        [{"name": "search", "start": "1000", "end": 2000}],
        [{"name": "search", "start": True, "end": 2000}],
        [{"name": "search", "start": -5, "end": 2000}],
        [{"name": "search", "start": float("nan"), "end": 2000}],
        [{"name": "search", "start": 2000, "end": 1000}],
        [{"name": "search", "start": 1000}],
        [{"name": "search", "start": 0, "end": 25 * 3600 * 1000}],
        [{"name": "other", "start": 1000, "end": 2000}],
        [{"start": 1000, "end": 2000}],
    ],
)
def test_malformed_or_unmatched_reported_timings_are_ignored(raw: object):
    from litellm.integrations.langfuse.tool_timing import reported_timings

    assert dict(reported_timings(raw, (("call_a", "search"),))) == {}


def test_an_older_run_the_caller_never_delivered_does_not_take_the_place_of_the_latest_runs():
    from litellm.integrations.langfuse.tool_timing import reported_timings

    calls = (("call_1", "search"), ("call_2", "search"))
    timings = reported_timings([_entry("search", 0, 9), _entry("search", 20, 21), _entry("search", 21, 23)], calls)

    assert {call_id: timing.duration_ms for call_id, timing in timings.items()} == {"call_1": 1000, "call_2": 2000}


@pytest.mark.parametrize(
    "runs, fits",
    [
        ([_entry("a", 0, 4), _entry("b", 4, 9)], True),
        ([_entry("a", 0, 4), _entry("b", 4, 9.9)], True),
        ([_entry("a", 0, 4), _entry("b", 4, 11)], False),
        ([_entry("a", 0, 1), _entry("b", 600, 601)], False),
    ],
    ids=["fills the window", "within clock slack", "longer than the window", "runs far apart"],
)
def test_reported_timings_that_do_not_fit_the_window_the_gateway_saw_are_not_used(runs: list[object], fits: bool):
    from litellm.integrations.langfuse.tool_timing import reported_timings, reported_windows

    timings = reported_timings(runs, (("call_a", "a"), ("call_b", "b")))

    windows = reported_windows(handed_out_at=_HANDED_OUT, delivered_at=_DELIVERED, timings=timings)

    assert (set(windows) == {"call_a", "call_b"}) is fits
    assert fits or dict(windows) == {}


def test_the_first_text_reported_for_a_subject_is_repeated_exactly_and_kept_per_trace():
    from litellm.integrations.langfuse.tool_timing import first_text

    store = InMemoryCache()
    asked = 'She said "hi" and asked: weather?'

    seen = tuple(
        first_text(store=store, trace_id=trace_id, subject="agent:Planner", text=text)
        for trace_id, text in (("trace-a", asked), ("trace-a", "a later, longer prompt"), ("trace-b", "another"))
    )

    assert seen == (asked, asked, "another")
