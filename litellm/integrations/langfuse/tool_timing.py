"""How long the caller took to run a tool, measured from the two moments the gateway does see.

The gateway hands a tool call to the caller when a model reply ends, and gets the result back when the next request
starts. The first moment is kept in the shared cache, so the instance that receives the next request can read it.
The window also holds the network round trip and whatever else the caller did before answering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from types import MappingProxyType
from typing import Final

import litellm
from litellm.caching.base_cache import BaseCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.litellm_core_utils.core_helpers import as_str_mapping

_MOMENT_TTL_SECONDS: Final = 3600
_MAX_REPORTED_MS: Final = 24 * 3600 * 1000.0
_SINGLE_PROCESS_STORE: Final = InMemoryCache()


def shared_store() -> BaseCache:
    """Redis when the gateway caches there, so every instance sees the same moments. One process otherwise."""
    configured: Final = litellm.cache.cache if litellm.cache is not None else None
    return configured if isinstance(configured, RedisCache) else _SINGLE_PROCESS_STORE


def _key(moment: str, trace_id: str, call_id: str) -> str:
    return f"langfuse_tool_call_{moment}:{trace_id}:{call_id}"


def _moment(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def remember_handed_out(*, store: BaseCache, trace_id: str, call_ids: Iterable[str], at: datetime | None) -> None:
    if at is None:
        return
    for call_id in call_ids:
        store.set_cache(_key("handed_out", trace_id, call_id), at.timestamp(), ttl=_MOMENT_TTL_SECONDS)


def first_seen_at(*, store: BaseCache, trace_id: str, subject: str, at: datetime | None) -> datetime | None:
    """The earliest ``at`` any instance has reported for ``subject`` in this trace, which starts its observation."""
    if at is None:
        return None
    now: Final = at.timestamp()
    first: Final = _moment(store.get_cache(_key("first_seen", trace_id, subject)))
    if first is not None and first <= now:
        return at - timedelta(seconds=now - first)
    store.set_cache(_key("first_seen", trace_id, subject), now, ttl=_MOMENT_TTL_SECONDS)
    return at


def tool_window(
    *, store: BaseCache, trace_id: str, call_id: str, delivered_at: datetime | None
) -> tuple[datetime | None, datetime | None]:
    """When the tool call left the gateway and when its result first came back.

    Both are ``delivered_at`` when the call was never seen leaving. A request that repeats an already delivered
    result, such as a retry, keeps the first delivery, so the wait before the retry is not counted as tool time.
    """
    if delivered_at is None:
        return None, None
    now: Final = delivered_at.timestamp()
    handed_out: Final = _moment(store.get_cache(_key("handed_out", trace_id, call_id)))
    if handed_out is None or handed_out > now:
        return delivered_at, delivered_at
    first_delivery: Final = _moment(store.get_cache(_key("delivered", trace_id, call_id)))
    if first_delivery is not None and handed_out <= first_delivery <= now:
        ended: Final = delivered_at - timedelta(seconds=now - first_delivery)
        return ended - timedelta(seconds=first_delivery - handed_out), ended
    store.set_cache(_key("delivered", trace_id, call_id), now, ttl=_MOMENT_TTL_SECONDS)
    return delivered_at - timedelta(seconds=now - handed_out), delivered_at


@dataclass(frozen=True, slots=True)
class ReportedTiming:
    """How long the caller says one tool ran. ``started_ms`` is its own clock, or None when it sent a duration only."""

    started_ms: float | None
    duration_ms: float


def _milliseconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if isfinite(value) and value >= 0 else None


def _reported_timing(value: object) -> ReportedTiming | None:
    duration: Final = _milliseconds(value)
    if duration is not None:
        return ReportedTiming(started_ms=None, duration_ms=duration) if duration <= _MAX_REPORTED_MS else None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        return None
    started: Final = _milliseconds(value[0])
    ended: Final = _milliseconds(value[1])
    if started is None or ended is None or not 0 <= ended - started <= _MAX_REPORTED_MS:
        return None
    return ReportedTiming(started_ms=started, duration_ms=ended - started)


def reported_timings(raw: object, call_ids: Iterable[str]) -> Mapping[str, ReportedTiming]:
    """The ``tool_timings`` a caller sent, kept for the tool calls this request delivers and only when well formed.

    Each value is either ``[start_ms, end_ms]`` on the caller's clock or a duration in milliseconds.
    """
    sent: Final = as_str_mapping(raw)
    if sent is None:
        return MappingProxyType({})
    parsed: Final = ((call_id, _reported_timing(sent.get(call_id))) for call_id in call_ids)
    return MappingProxyType({call_id: timing for call_id, timing in parsed if timing is not None})


def reported_windows(
    *, handed_out_at: datetime | None, delivered_at: datetime, timings: Mapping[str, ReportedTiming]
) -> Mapping[str, tuple[datetime, datetime]]:
    """Where each reported tool sits on the gateway's clock.

    Only the durations and the gaps between the tools come from the caller, so a caller whose clock is off still
    lands in the right place. The earliest tool starts when its call left the gateway, or, when that moment is
    unknown, the batch ends when its results arrived.
    """
    starts: Final = tuple(timing.started_ms for timing in timings.values() if timing.started_ms is not None)
    first_started_ms: Final = min(starts) if starts else 0.0
    offsets: Final = {
        call_id: (timing.started_ms - first_started_ms) if timing.started_ms is not None else 0.0
        for call_id, timing in timings.items()
    }
    batch_ms: Final = max((offsets[call_id] + timing.duration_ms for call_id, timing in timings.items()), default=0.0)
    anchor: Final = handed_out_at if handed_out_at is not None else delivered_at - timedelta(milliseconds=batch_ms)
    return MappingProxyType(
        {
            call_id: (
                anchor + timedelta(milliseconds=offsets[call_id]),
                anchor + timedelta(milliseconds=offsets[call_id] + timing.duration_ms),
            )
            for call_id, timing in timings.items()
        }
    )
