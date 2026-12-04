"""How long the caller took to run a tool, measured from the two moments the gateway does see.

The gateway hands a tool call to the caller when a model reply ends, and gets the result back when the next request
starts. The first moment is kept in the shared cache, so the instance that receives the next request can read it.
The window also holds the network round trip and whatever else the caller did before answering.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Final

import litellm
from litellm.caching.base_cache import BaseCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache

_MOMENT_TTL_SECONDS: Final = 3600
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
