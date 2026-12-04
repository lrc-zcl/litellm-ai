from datetime import UTC, datetime, timedelta

import pytest

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.integrations.langfuse.tool_timing import remember_handed_out, tool_started_at

_HANDED_OUT = datetime(2026, 1, 5, 9, 30, 0, tzinfo=UTC)


@pytest.mark.parametrize("delivered_at", [_HANDED_OUT + timedelta(seconds=2.5), datetime(2026, 1, 5, 9, 30, 2, 500000)])
def test_tool_starts_when_another_reader_of_the_store_saw_its_call_leave(delivered_at: datetime):
    store = InMemoryCache()
    handed_out = _HANDED_OUT if delivered_at.tzinfo else delivered_at - timedelta(seconds=2.5)
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_1", "call_2"), at=handed_out)

    started = tuple(
        tool_started_at(store=store, trace_id="trace-a", call_id=call_id, delivered_at=delivered_at)
        for call_id in ("call_1", "call_2")
    )

    assert started == (handed_out, handed_out)
    assert started[0].tzinfo is delivered_at.tzinfo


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

    assert tool_started_at(store=store, trace_id=trace_id, call_id=call_id, delivered_at=delivered_at) == delivered_at


def test_a_later_hand_out_of_a_reused_call_id_replaces_the_earlier_one():
    store = InMemoryCache()
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_0",), at=_HANDED_OUT)
    remember_handed_out(store=store, trace_id="trace-a", call_ids=("call_0",), at=_HANDED_OUT + timedelta(seconds=10))

    started = tool_started_at(
        store=store, trace_id="trace-a", call_id="call_0", delivered_at=_HANDED_OUT + timedelta(seconds=11)
    )

    assert started == _HANDED_OUT + timedelta(seconds=10)
