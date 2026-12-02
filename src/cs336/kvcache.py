from __future__ import annotations

import torch
from torch import Tensor


KVCacheLayer = tuple[Tensor, Tensor]
KVCache = tuple[KVCacheLayer, ...]


def append_key_value(
    past_key_value: KVCacheLayer | None,
    key: Tensor,
    value: Tensor,
) -> KVCacheLayer:
    """Append newly projected keys and values to one layer's cache."""
    if past_key_value is None:
        return key, value

    past_key, past_value = past_key_value
    return (
        torch.cat((past_key, key), dim=-2),
        torch.cat((past_value, value), dim=-2),
    )


def cache_sequence_length(cache: KVCache) -> int:
    """Return the cached sequence length."""
    return cache[0][0].shape[-2]


def validate_kv_cache(
    cache: KVCache,
    *,
    num_layers: int,
    batch_size: int,
    num_heads: int,
    head_dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> int:
    """Return a cache's sequence length."""
    return cache_sequence_length(cache)


def kv_cache_nbytes(cache: KVCache) -> int:
    """Return the number of bytes occupied by cached key/value tensors."""
    return sum(
        key.numel() * key.element_size() + value.numel() * value.element_size()
        for key, value in cache
    )
