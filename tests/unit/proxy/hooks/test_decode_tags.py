import pytest

from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks import PROXY_HOOKS
from litellm.proxy.hooks.decode_tags import DecodeTags, decode_tag


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("level_one:%E6%95%B0%E6%8D%AE%E9%83%A8", "level_one:数据部"),
        ("level_two:%E7%A0%94%E5%8F%91", "level_two:研发"),
        ("level_three:a%20b", "level_three:a b"),
        ("level_one:plain", "level_one:plain"),
        ("level_one:a%3Ab", "level_one:a:b"),
        ("level_one:%FF", "level_one:�"),
        ("level_four:%E6%95%B0", "level_four:%E6%95%B0"),
        ("team:%E6%95%B0", "team:%E6%95%B0"),
        ("%E6%95%B0", "%E6%95%B0"),
        (123, 123),
        (None, None),
    ],
)
def test_decode_tag_only_decodes_percent_encoded_level_tags(tag: object, expected: object):
    assert decode_tag(tag) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
async def test_pre_call_hook_decodes_level_tags_and_keeps_other_tags(metadata_key: str):
    metadata = {"tags": ["level_one:%E6%95%B0", "prod", "team:%E6%95%B0"], "user": "u1"}
    data: dict[str, object] = {"model": "m", metadata_key: metadata}

    result = await DecodeTags().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="completion"
    )

    assert result is None
    assert data[metadata_key] is metadata
    assert metadata == {"tags": ["level_one:数", "prod", "team:%E6%95%B0"], "user": "u1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        {"model": "m"},
        {"metadata": None},
        {"metadata": "level_one:%E6%95%B0"},
        {"metadata": {"user": "u1"}},
        {"metadata": {"tags": "level_one:%E6%95%B0"}},
        {"litellm_metadata": {"tags": None}},
    ],
)
async def test_pre_call_hook_leaves_requests_without_a_tag_list_unchanged(data: dict[str, object]):
    expected = {key: dict(value) if isinstance(value, dict) else value for key, value in data.items()}

    await DecodeTags().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="completion"
    )

    assert data == expected


def test_decode_tags_runs_on_every_proxy_without_config():
    assert PROXY_HOOKS["decode_tags"] is DecodeTags
