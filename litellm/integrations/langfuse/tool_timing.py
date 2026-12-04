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

_HANDED_OUT_TTL_SECONDS: Final = 3600
_SINGLE_PROCESS_STORE: Final = InMemoryCache()


def shared_store() -> BaseCache:
    return litellm.cache.cache if litellm.cache is not None else _SINGLE_PROCESS_STORE


def _key(trace_id: str, call_id: str) -> str:
    return f"langfuse_tool_call_handed_out:{trace_id}:{call_id}"


def remember_handed_out(*, store: BaseCache, trace_id: str, call_ids: Iterable[str], at: datetime | None) -> None:
    if at is None:
        return
    for call_id in call_ids:
        store.set_cache(_key(trace_id, call_id), at.timestamp(), ttl=_HANDED_OUT_TTL_SECONDS)


def tool_started_at(*, store: BaseCache, trace_id: str, call_id: str, delivered_at: datetime | None) -> datetime | None:
    """When the tool call left the gateway, or ``delivered_at`` when that moment is unknown or lies after it."""
    if delivered_at is None:
        return None
    handed_out: Final = store.get_cache(_key(trace_id, call_id))
    if isinstance(handed_out, bool) or not isinstance(handed_out, (int, float)):
        return delivered_at
    return delivered_at - timedelta(seconds=max(delivered_at.timestamp() - handed_out, 0.0))
