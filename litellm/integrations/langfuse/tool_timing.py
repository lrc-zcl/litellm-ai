"""How long the caller took to run a tool, measured from the two moments the gateway does see.

The gateway hands a tool call to the caller when a model reply ends, and gets the result back when the next request
starts. The first moment is kept in the shared cache, so the instance that receives the next request can read it.
The window also holds the network round trip and whatever else the caller did before answering.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import chain
from math import isfinite
from types import MappingProxyType
from typing import Final

import litellm
from litellm.caching.base_cache import BaseCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.litellm_core_utils.core_helpers import as_str_mapping

_MOMENT_TTL_SECONDS: Final = 3600
_MAX_KEPT_CHARS: Final = 4000
_MAX_REPORTED_MS: Final = 24 * 3600 * 1000.0
_CLOCK_SLACK: Final = timedelta(seconds=1)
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


def _decoded_text(value: object) -> str | None:
    """Redis hands the stored JSON string back decoded, the in-process store hands it back as written."""
    if not isinstance(value, str):
        return None
    try:
        decoded: Final = json.loads(value)
    except ValueError:
        return value
    return decoded if isinstance(decoded, str) else value


def first_text(*, store: BaseCache, trace_id: str, subject: str, text: str) -> str:
    """The first ``text`` any instance reported for ``subject`` in this trace, so later reports repeat it."""
    kept: Final = _decoded_text(store.get_cache(_key("first_text", trace_id, subject)))
    if kept:
        return kept
    store.set_cache(_key("first_text", trace_id, subject), json.dumps(text[:_MAX_KEPT_CHARS]), ttl=_MOMENT_TTL_SECONDS)
    return text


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
    """When the caller says one tool ran, on the caller's own clock."""

    started_ms: float
    duration_ms: float


@dataclass(frozen=True, slots=True)
class _SentTiming:
    call_id: str | None
    name: str | None
    timing: ReportedTiming


def _milliseconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if isfinite(value) and value >= 0 else None


def _sent_timing(entry: object) -> _SentTiming | None:
    fields: Final = as_str_mapping(entry)
    if fields is None:
        return None
    started: Final = _milliseconds(fields.get("start"))
    ended: Final = _milliseconds(fields.get("end"))
    if started is None or ended is None or not 0 <= ended - started <= _MAX_REPORTED_MS:
        return None
    call_id: Final = fields.get("id")
    name: Final = fields.get("name")
    return _SentTiming(
        call_id=call_id if isinstance(call_id, str) and call_id else None,
        name=name if isinstance(name, str) and name else None,
        timing=ReportedTiming(started_ms=started, duration_ms=ended - started),
    )


def _latest_runs(call_ids: Sequence[str], runs: Sequence[ReportedTiming]) -> Iterable[tuple[str, ReportedTiming]]:
    return zip(call_ids, runs[max(len(runs) - len(call_ids), 0) :], strict=False)


def reported_timings(raw: object, calls: Sequence[tuple[str, str | None]]) -> Mapping[str, ReportedTiming]:
    """The tool timings a caller sent, matched to the ``(call id, tool name)`` pairs this request delivers.

    ``raw`` is a list of ``{"name": ..., "start": ms, "end": ms}`` entries in the order the tools ran. An entry
    that carries the call's ``id`` goes to that call. The rest are matched by tool name, the latest runs of a
    tool to the calls of that tool in order, so a caller that only wraps its tool functions never needs the call
    ids and an older run it never delivered is left out. Malformed entries are dropped.
    """
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return MappingProxyType({})
    sent: Final = tuple(entry for entry in (_sent_timing(item) for item in raw) if entry is not None)
    call_ids: Final = frozenset(call_id for call_id, _ in calls)
    by_id: Final = {entry.call_id: entry.timing for entry in sent if entry.call_id in call_ids}
    unclaimed: Final = tuple(entry for entry in sent if entry.call_id not in call_ids)
    waiting: Final = tuple((call_id, name) for call_id, name in calls if call_id not in by_id)
    by_name: Final = chain.from_iterable(
        _latest_runs(
            tuple(call_id for call_id, call_name in waiting if call_name == name),
            tuple(entry.timing for entry in unclaimed if entry.name == name),
        )
        for name in frozenset(name for _, name in waiting if name is not None)
    )
    return MappingProxyType({**by_id, **dict(by_name)})


def reported_windows(
    *, handed_out_at: datetime | None, delivered_at: datetime, timings: Mapping[str, ReportedTiming]
) -> Mapping[str, tuple[datetime, datetime]]:
    """Where each reported tool sits on the gateway's clock.

    Only the durations and the gaps between the tools come from the caller, so a caller whose clock is off still
    lands in the right place. The earliest tool starts when its call left the gateway, or, when that moment is
    unknown, the batch ends when its results arrived. Timings that would not fit between those two moments do not
    describe this batch, so none of them is used.
    """
    first_started_ms: Final = min((timing.started_ms for timing in timings.values()), default=0.0)
    offsets: Final = {call_id: timing.started_ms - first_started_ms for call_id, timing in timings.items()}
    batch_ms: Final = max((offsets[call_id] + timing.duration_ms for call_id, timing in timings.items()), default=0.0)
    if handed_out_at is not None and timedelta(milliseconds=batch_ms) > delivered_at - handed_out_at + _CLOCK_SLACK:
        return MappingProxyType({})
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
