from collections.abc import Mapping
from typing import Final
from urllib.parse import unquote

from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth

_ENCODED_TAG_PREFIXES: Final = ("level_one:", "level_two:", "level_three:")
_METADATA_KEYS: Final = ("metadata", "litellm_metadata")


def decode_tag(tag: object) -> object:
    if not isinstance(tag, str) or not tag.startswith(_ENCODED_TAG_PREFIXES) or "%" not in tag:
        return tag
    prefix, _, value = tag.partition(":")
    return f"{prefix}:{unquote(value, errors='replace')}"


class DecodeTags(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: Mapping[str, object],
        call_type: str,
    ) -> None:
        for key in _METADATA_KEYS:
            metadata = data.get(key)
            if not isinstance(metadata, dict):
                continue
            tags = metadata.get("tags")
            if isinstance(tags, list):
                metadata["tags"] = [decode_tag(tag) for tag in tags]
