from __future__ import annotations

import importlib
import os
from typing import Any

import numpy as np

from horizon_core import apply_horizon_np, apply_horizon_torch


def scale_query_after_rope(
    query: Any,
    positions: Any,
    alpha: float,
    l0: int,
    head_size: int = 512,
    scope: str = "all_dims",
    partial_rotary_factor: float = 0.25,
) -> Any:
    if alpha <= 0.0:
        return query
    if isinstance(query, np.ndarray):
        pos = np.asarray(positions, dtype=np.int64).reshape(-1)
        if not np.any((pos + 1) > l0):
            return query
        orig_shape = query.shape
        q_3d = query.reshape(pos.shape[0], -1, head_size)
        scaled = apply_horizon_np(
            q_3d,
            positions=pos,
            alpha=alpha,
            l0=l0,
            scope=scope,
            partial_rotary_factor=partial_rotary_factor,
        )
        return scaled.reshape(orig_shape)

    pos_flat = positions.reshape(-1)
    orig_shape = query.shape
    q_3d = query.reshape(pos_flat.shape[0], -1, head_size)
    scaled = apply_horizon_torch(
        q_3d,
        positions=pos_flat,
        alpha=alpha,
        l0=l0,
        scope=scope,
        partial_rotary_factor=partial_rotary_factor,
    )
    return scaled.reshape(orig_shape)


def patch_rope_class(
    rope_cls: type[Any],
    alpha: float,
    l0: int,
    scope: str = "all_dims",
    global_head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
) -> bool:
    orig_forward = getattr(rope_cls, "_horizon_orig_forward", None)
    if orig_forward is None:
        orig_forward = rope_cls.forward
        rope_cls._horizon_orig_forward = orig_forward

    def wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        positions = args[0] if args else kwargs.get("positions")
        result = orig_forward(self, *args, **kwargs)
        head_size = int(getattr(self, "head_size", global_head_dim))
        if head_size != global_head_dim or positions is None:
            return result
        if isinstance(result, tuple):
            q_out = result[0]
            q_scaled = scale_query_after_rope(
                q_out,
                positions=positions,
                alpha=alpha,
                l0=l0,
                head_size=head_size,
                scope=scope,
                partial_rotary_factor=partial_rotary_factor,
            )
            return (q_scaled, *result[1:])
        return scale_query_after_rope(
            result,
            positions=positions,
            alpha=alpha,
            l0=l0,
            head_size=head_size,
            scope=scope,
            partial_rotary_factor=partial_rotary_factor,
        )

    rope_cls.forward = wrapped_forward
    rope_cls._horizon_config = {
        "alpha": float(alpha),
        "l0": int(l0),
        "scope": scope,
        "global_head_dim": int(global_head_dim),
    }
    return True


def install_vllm_horizon_patch(
    alpha: float,
    l0: int,
    scope: str = "all_dims",
    global_head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
) -> dict[str, Any]:
    os.environ["HORIZON_ALPHA"] = str(alpha)
    os.environ["HORIZON_L0"] = str(l0)
    os.environ["HORIZON_SCOPE"] = scope
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    candidates = (
        ("vllm.model_executor.layers.rotary_embedding.gemma4_rope", "Gemma4RotaryEmbedding"),
        ("vllm.model_executor.layers.rotary_embedding", "Gemma4RotaryEmbedding"),
        ("vllm.model_executor.models.gemma4", "Gemma4RotaryEmbedding"),
    )
    patched: list[str] = []
    for mod_name, cls_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                patch_rope_class(
                    cls,
                    alpha=alpha,
                    l0=l0,
                    scope=scope,
                    global_head_dim=global_head_dim,
                    partial_rotary_factor=partial_rotary_factor,
                )
                patched.append(f"{mod_name}.{cls_name}")
        except ImportError:
            continue

    return {
        "installed": bool(patched),
        "patched_targets": patched,
        "alpha": float(alpha),
        "l0": int(l0),
        "scope": scope,
    }
