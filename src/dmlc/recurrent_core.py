"""Pillar B: Weight-Tied Recurrent Depth & Continuous Latent-Space Reasoning Core.

Decouples sequential logical circuit depth from static parameter count via an
input-injected shared-weight Transformer stack modulated by step-conditioned
AdaLN-Zero and governed by a smooth Geometric Hazard adaptive ponder gate,
with exact post-halting latent state freezing, active-only external memory
query packing, and bit-accurate equivalence with incremental decoding.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import ProductKeyExternalMemory, _guard_no_grad_autocast_cache

_CORE_UID_COUNTER = itertools.count(1)


def _invalidate_step_cache_post_hook(
    module: nn.Module, _incompatible_keys: object
) -> None:
    """Module-level picklable post-hook invalidating step cache & stream binding on load."""
    if hasattr(module, "invalidate_step_cache"):
        module.invalidate_step_cache()


class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalization operating strictly along feature dim=-1."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight.to(x.dtype)


def ada_rms_norm(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Adaptive RMSNorm modulated by loop-step scale (1 + gamma) and shift beta."""
    x_f = x.float()
    rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (x_f * rms).to(x.dtype)
    return normed * (1.0 + gamma.to(x.dtype)) + beta.to(x.dtype)


class IncrementalLoopKVCache:
    """Pre-allocated / per-loop demand-paged K/V, validity, and frozen-state cache.

    Eliminates O(C^2) prefix-rewrite traffic from per-step torch.cat while
    persisting concept K/V states and per-sample key-validity masks across
    streaming forward_incremental calls, with per-loop demand allocation
    (no over-reservation on front-heavy halting spikes), model/weight-generation
    binding, and atomic metadata rollback on failed calls.
    """

    def __init__(
        self,
        max_loops: int,
        num_core_layers: int,
        num_heads: int,
        head_dim: int,
        d_model: int,
        page_size: int = 64,
    ) -> None:
        self.max_loops = max_loops
        self.num_core_layers = num_core_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.d_model = d_model
        self.page_size = max(int(page_size), 1)
        self.reset()

    def reset(self) -> None:
        """Reset all cached buffers, lengths, counters, and model bindings."""
        self.total_concepts: int = 0
        self._frozen_buf: Optional[torch.Tensor] = None
        self._valid_buf: Optional[torch.Tensor] = None
        self._k_bufs: List[List[Optional[torch.Tensor]]] = [
            [None for _ in range(self.num_core_layers)]
            for _ in range(self.max_loops)
        ]
        self._v_bufs: List[List[Optional[torch.Tensor]]] = [
            [None for _ in range(self.num_core_layers)]
            for _ in range(self.max_loops)
        ]
        self._filled_lens: List[List[int]] = [
            [0 for _ in range(self.num_core_layers)] for _ in range(self.max_loops)
        ]
        self._reserve_hint: int = 0
        self.q_projected_positions: int = 0
        self.backfill_kv_positions: int = 0
        self.q_projected_sample_positions: int = 0
        self.cumulative_active_concept_steps: int = 0
        self.cumulative_memory_query_count: int = 0
        self._owner_signature: Optional[Tuple[object, ...]] = None
        self._batch_size: Optional[int] = None
        self._device: Optional[torch.device] = None
        self._input_dtype: Optional[torch.dtype] = None
        self._kv_dtype: Optional[torch.dtype] = None
        self._allocated_in_inference_mode: bool = False

    def clear(self) -> None:
        """Alias for reset()."""
        self.reset()

    def has_state(self) -> bool:
        """Return True if cache holds any historical stream state or binding."""
        return (
            self._owner_signature is not None
            or self.total_concepts > 0
            or self._frozen_buf is not None
            or any(t is not None for row in self._k_bufs for t in row)
        )

    def _has_inference_buffers(self) -> bool:
        if self._frozen_buf is not None and self._frozen_buf.is_inference():
            return True
        if self._valid_buf is not None and self._valid_buf.is_inference():
            return True
        for group in (self._k_bufs, self._v_bufs):
            for row in group:
                for t in row:
                    if t is not None and t.is_inference():
                        return True
        return False

    def _snapshot_metadata(self) -> Tuple[object, ...]:
        return (
            self.total_concepts,
            [row[:] for row in self._filled_lens],
            self._reserve_hint,
            self.q_projected_positions,
            self.backfill_kv_positions,
            self.q_projected_sample_positions,
            self.cumulative_active_concept_steps,
            self.cumulative_memory_query_count,
            self._owner_signature,
            self._batch_size,
            self._device,
            self._input_dtype,
            self._kv_dtype,
            self._allocated_in_inference_mode,
        )

    def _restore_metadata(self, snap: Tuple[object, ...]) -> None:
        (
            self.total_concepts,
            filled_copy,
            self._reserve_hint,
            self.q_projected_positions,
            self.backfill_kv_positions,
            self.q_projected_sample_positions,
            self.cumulative_active_concept_steps,
            self.cumulative_memory_query_count,
            self._owner_signature,
            self._batch_size,
            self._device,
            self._input_dtype,
            self._kv_dtype,
            self._allocated_in_inference_mode,
        ) = snap  # type: ignore[misc]
        self._filled_lens = [row[:] for row in filled_copy]  # type: ignore[attr-defined]

    def _snapshot_buffers(
        self,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        List[List[Optional[torch.Tensor]]],
        List[List[Optional[torch.Tensor]]],
    ]:
        return (
            self._frozen_buf,
            self._valid_buf,
            [row[:] for row in self._k_bufs],
            [row[:] for row in self._v_bufs],
        )

    def _restore_buffers(
        self,
        snap: Tuple[
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            List[List[Optional[torch.Tensor]]],
            List[List[Optional[torch.Tensor]]],
        ],
    ) -> None:
        frozen_buf, valid_buf, k_copy, v_copy = snap
        self._frozen_buf = frozen_buf
        self._valid_buf = valid_buf
        self._k_bufs = [row[:] for row in k_copy]
        self._v_bufs = [row[:] for row in v_copy]

    def _next_paged_capacity(self, cur_cap: int, target_need: int) -> int:
        """Compute bounded capacity growth with sub-page doubling and fixed-page ceiling.

        Caps tail over-reservation per active loop strictly below page_size columns
        once capacity reaches page_size, preventing 2x capacity overshoot on late
        high-depth bursts.
        """
        if target_need <= self.page_size:
            return min(max(target_need, cur_cap * 2), self.page_size)
        paged = ((target_need + self.page_size - 1) // self.page_size) * self.page_size
        if self._reserve_hint >= target_need:
            return min(paged, max(target_need, self._reserve_hint))
        return paged

    def reserve(
        self,
        bsz: int,
        target_concepts: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Ensure frozen-state & validity buffers hold target_concepts without per-step cat."""
        if self._frozen_buf is not None:
            if (
                self._frozen_buf.size(0) != bsz
                or self._frozen_buf.device != device
                or self._frozen_buf.dtype != dtype
            ):
                raise ValueError(
                    f"IncrementalLoopKVCache batch/device/dtype mismatch: "
                    f"expected ({self._frozen_buf.size(0)}, {self._frozen_buf.device}, {self._frozen_buf.dtype}), "
                    f"got ({bsz}, {device}, {dtype})."
                )
        self._reserve_hint = max(self._reserve_hint, target_concepts)
        if target_concepts <= 0:
            return
        if self._frozen_buf is None:
            cap = max(target_concepts, 1)
            self._frozen_buf = torch.empty(
                bsz, cap, self.d_model, device=device, dtype=dtype
            )
            self._valid_buf = torch.ones(bsz, cap, device=device, dtype=torch.bool)
        elif self._frozen_buf.size(1) < target_concepts:
            cur_cap = self._frozen_buf.size(1)
            new_cap = self._next_paged_capacity(cur_cap, target_concepts)
            new_buf = torch.empty(
                bsz, new_cap, self.d_model, device=device, dtype=dtype
            )
            new_valid = torch.ones(bsz, new_cap, device=device, dtype=torch.bool)
            if self.total_concepts > 0:
                new_buf[:, : self.total_concepts, :].copy_(
                    self._frozen_buf[:, : self.total_concepts, :]
                )
                if self._valid_buf is not None:
                    new_valid[:, : self.total_concepts].copy_(
                        self._valid_buf[:, : self.total_concepts]
                    )
            self._frozen_buf = new_buf
            self._valid_buf = new_valid

        if self._batch_size is None:
            self._batch_size = bsz
            self._device = device
            self._input_dtype = dtype
        if torch.is_inference_mode_enabled():
            self._allocated_in_inference_mode = True

    def set_valid(self, pos: int, valid_c: torch.Tensor) -> None:
        """Record per-sample validity [B] or [B, step_len] at concept position pos."""
        if valid_c.dim() == 1:
            valid_2d = valid_c.bool().unsqueeze(1)
        else:
            valid_2d = valid_c.bool()
        bsz, step_len = valid_2d.shape
        needed = pos + step_len
        if self._valid_buf is None:
            cap = max(needed, 1)
            self._valid_buf = torch.ones(
                bsz, cap, device=valid_2d.device, dtype=torch.bool
            )
        elif self._valid_buf.size(1) < needed:
            cur_cap = self._valid_buf.size(1)
            new_cap = self._next_paged_capacity(cur_cap, needed)
            new_valid = torch.ones(
                bsz, new_cap, device=valid_2d.device, dtype=torch.bool
            )
            new_valid[:, :cur_cap].copy_(self._valid_buf)
            self._valid_buf = new_valid
        self._valid_buf[:, pos:needed].copy_(valid_2d)

    def get_valid_slice(self, start: int, end: int) -> Optional[torch.Tensor]:
        """Return [B, end - start] historical validity mask when tracked."""
        if end <= start or self._valid_buf is None or self._valid_buf.size(1) < end:
            return None
        return self._valid_buf[:, start:end]

    def append_frozen(self, state_c: torch.Tensor) -> None:
        """Write converged concept state_c ([B, 1, d]) into pre-allocated buffer."""
        bsz, step_len, _ = state_c.shape
        needed = self.total_concepts + step_len
        self.reserve(bsz, needed, state_c.device, state_c.dtype)
        assert self._frozen_buf is not None
        self._frozen_buf[:, self.total_concepts : needed, :].copy_(state_c)
        self.total_concepts = needed

    def get_frozen_slice(self, start: int, end: int) -> Optional[torch.Tensor]:
        """Return zero-copy slice [B, end - start, d] of historical frozen states."""
        if end <= start:
            return None
        assert self._frozen_buf is not None
        return self._frozen_buf[:, start:end, :]

    def filled_len(self, loop_idx: int, layer_idx: int) -> int:
        return self._filled_lens[loop_idx][layer_idx]

    def append_kv(
        self,
        loop_idx: int,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        min_capacity: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write (k_new, v_new) in-place with per-loop demand paging and return views."""
        bsz, _, add_len, _ = k_new.shape
        cur_len = self._filled_lens[loop_idx][layer_idx]
        needed = cur_len + add_len
        target_need = max(needed, int(min_capacity))
        k_buf = self._k_bufs[loop_idx][layer_idx]
        v_buf = self._v_bufs[loop_idx][layer_idx]
        if k_buf is None or v_buf is None:
            init_cap = max(target_need, 1)
            k_buf = torch.empty(
                bsz,
                self.num_heads,
                init_cap,
                self.head_dim,
                device=k_new.device,
                dtype=k_new.dtype,
            )
            v_buf = torch.empty_like(k_buf)
            self._k_bufs[loop_idx][layer_idx] = k_buf
            self._v_bufs[loop_idx][layer_idx] = v_buf
            if torch.is_inference_mode_enabled():
                self._allocated_in_inference_mode = True
        elif k_buf.size(2) < target_need:
            cur_cap = k_buf.size(2)
            new_cap = self._next_paged_capacity(cur_cap, target_need)
            new_k = torch.empty(
                bsz,
                self.num_heads,
                new_cap,
                self.head_dim,
                device=k_new.device,
                dtype=k_new.dtype,
            )
            new_v = torch.empty_like(new_k)
            if cur_len > 0:
                new_k[:, :, :cur_len, :].copy_(k_buf[:, :, :cur_len, :])
                new_v[:, :, :cur_len, :].copy_(v_buf[:, :, :cur_len, :])
            k_buf, v_buf = new_k, new_v
            self._k_bufs[loop_idx][layer_idx] = k_buf
            self._v_bufs[loop_idx][layer_idx] = v_buf
            if torch.is_inference_mode_enabled():
                self._allocated_in_inference_mode = True

        if self._kv_dtype is None:
            self._kv_dtype = k_buf.dtype
        k_buf[:, :, cur_len:needed, :].copy_(k_new)
        v_buf[:, :, cur_len:needed, :].copy_(v_new)
        self._filled_lens[loop_idx][layer_idx] = needed
        return k_buf[:, :, :needed, :], v_buf[:, :, :needed, :]

    def per_step_cache_lengths(self, upto_steps: Optional[int] = None) -> List[int]:
        limit = (
            self.max_loops
            if upto_steps is None
            else min(max(upto_steps, 0), self.max_loops)
        )
        if self.num_core_layers == 0:
            return [0 for _ in range(limit)]
        return [self._filled_lens[k][0] for k in range(limit)]

    def allocated_kv_positions(self) -> int:
        """Total physically reserved K/V sequence positions per layer across all loops."""
        if self.num_core_layers == 0:
            return 0
        return sum(row[0].size(2) for row in self._k_bufs if row[0] is not None)

    def logical_kv_positions(self) -> int:
        """Total logical active K/V sequence positions per layer across all loops."""
        return sum(self.per_step_cache_lengths())

    def allocated_kv_bytes(self) -> int:
        """Total physically allocated bytes across all per-(loop, layer) K and V buffers."""
        return sum(
            t.numel() * t.element_size()
            for group in (self._k_bufs, self._v_bufs)
            for row in group
            for t in row
            if t is not None
        )

    def logical_kv_bytes(self) -> int:
        """Total logical K+V bytes corresponding to active filled prefix lengths L_k."""
        elem_bytes = 0
        bsz = self._batch_size or 0
        for row in self._k_bufs:
            for t in row:
                if t is not None:
                    elem_bytes = t.element_size()
                    bsz = t.size(0)
                    break
            if elem_bytes > 0:
                break
        if elem_bytes == 0 and self._kv_dtype is not None:
            elem_bytes = torch.empty((), dtype=self._kv_dtype).element_size()
        elif elem_bytes == 0 and self._frozen_buf is not None:
            elem_bytes = self._frozen_buf.element_size()
            bsz = self._frozen_buf.size(0)
        return (
            2
            * bsz
            * self.num_core_layers
            * self.num_heads
            * self.head_dim
            * self.logical_kv_positions()
            * elem_bytes
        )


class CausalConceptSelfAttention(nn.Module):
    """Strictly causal multi-head self-attention over compressed concept sequence."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def project_kv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project only (K, V) from qkv.weight[d_model:] (2*d^2 weights/MACs = 4*d^2 FLOPs, skips unused Q)."""
        bsz, seq_len, _ = x.shape
        kv_weight = self.qkv.weight[self.d_model :, :]
        kv = F.linear(x, kv_weight).view(
            bsz, seq_len, 2, self.num_heads, self.head_dim
        )
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        return k, v

    @staticmethod
    def _has_internal_or_left_padding(key_valid_mask: torch.Tensor) -> bool:
        """Return True iff an invalid key precedes a valid query within any row.

        All-valid, all-invalid, and purely right-padded rows are non-increasing boolean
        prefixes (1..10..0), for which causal masking already excludes every right-padded
        key position from every valid query without allocating an O(C^2) boolean mask.
        """
        if key_valid_mask.size(1) <= 1 or key_valid_mask.device.type == "meta":
            return False
        kv = key_valid_mask.bool()
        return bool((~kv[:, :-1] & kv[:, 1:]).any())

    @staticmethod
    def _build_causal_key_mask(
        seq_c: int, key_valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct reusable [B, 1, C, C] causal + valid-key SDPA mask and row gate."""
        device = key_valid_mask.device
        causal = torch.ones(seq_c, seq_c, dtype=torch.bool, device=device).tril()
        allow = (
            causal.unsqueeze(0).unsqueeze(0)
            & key_valid_mask.bool()[:, None, None, :]
        )
        row_has_key = allow.any(dim=-1, keepdim=True)
        diag_fallback = torch.eye(seq_c, dtype=torch.bool, device=device).view(
            1, 1, seq_c, seq_c
        )
        safe_mask = torch.where(row_has_key, allow, diag_fallback)
        return safe_mask, row_has_key

    @staticmethod
    def _masked_single_query_sdpa(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_valid_mask: Optional[torch.Tensor] = None,
        active_query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run single-query SDPA masking invalid key positions while guarding all-False rows."""
        if key_valid_mask is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=False)
        if k.device.type != "meta":
            kv = key_valid_mask.bool()
            if active_query_mask is not None:
                aq = active_query_mask.bool().reshape(-1, 1)
                no_invalid_on_active = not bool((aq & (~kv)).any())
            else:
                no_invalid_on_active = bool(kv.all())
            if no_invalid_on_active:
                return F.scaled_dot_product_attention(q, k, v, is_causal=False)
        allow = key_valid_mask.bool()[:, None, None, :]  # [B, 1, 1, L]
        row_has_key = allow.any(dim=-1, keepdim=True)  # [B, 1, 1, 1]
        fallback = torch.zeros_like(allow)
        if allow.size(-1) > 0:
            fallback[..., 0] = True
        safe_mask = torch.where(row_has_key, allow, fallback)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=safe_mask, is_causal=False
        )
        return attn_out * row_has_key.to(attn_out.dtype)

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: Optional[torch.Tensor] = None,
        precomputed_attn_mask: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        bsz, seq_c, _ = x.shape
        if seq_c == 0:
            return self.o_proj(x)
        qkv = self.qkv(x).view(bsz, seq_c, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, C, H, D_h]
        q = q.transpose(1, 2)  # [B, H, C, D_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if precomputed_attn_mask is not None:
            safe_mask, row_has_key = precomputed_attn_mask
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=safe_mask, is_causal=False
            )
            attn_out = attn_out * row_has_key.to(attn_out.dtype)
        elif key_valid_mask is None or (
            x.device.type != "meta"
            and not self._has_internal_or_left_padding(key_valid_mask)
        ):
            # Lower-triangular causal mask excludes all right-padded positions j > i
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if key_valid_mask is not None:
                attn_out = attn_out * key_valid_mask.bool()[:, None, :, None].to(
                    attn_out.dtype
                )
        else:
            safe_mask, row_has_key = self._build_causal_key_mask(seq_c, key_valid_mask)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=safe_mask, is_causal=False
            )
            attn_out = attn_out * row_has_key.to(attn_out.dtype)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_c, self.d_model)
        return self.o_proj(attn_out)

    def forward_single_query(
        self,
        h_query: torch.Tensor,
        h_kv_prefix: torch.Tensor,
        key_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Incremental single-concept causal query against prefix [0..c] representations.

        Args:
            h_query: [B, 1, d_model] normalized representation at current concept c.
            h_kv_prefix: [B, c + 1, d_model] normalized representations for 0..c.
            key_valid_mask: Optional [B, c + 1] boolean validity mask for prefix keys.
        """
        bsz, _prefix_len, _ = h_kv_prefix.shape
        q_all = self.qkv(h_query).view(bsz, 1, 3, self.num_heads, self.head_dim)
        q = q_all[:, :, 0].transpose(1, 2)  # [B, H, 1, D_h]

        k, v = self.project_kv(h_kv_prefix)

        attn_out = self._masked_single_query_sdpa(
            q, k, v, key_valid_mask=key_valid_mask
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
        return self.o_proj(attn_out)

    def forward_cached_step(
        self,
        h_cur: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        h_backfill: Optional[torch.Tensor] = None,
        loop_cache: Optional[IncrementalLoopKVCache] = None,
        loop_idx: int = 0,
        layer_idx: int = 0,
        key_valid_mask: Optional[torch.Tensor] = None,
        active_query_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Incremental single-concept causal query using true projected (K, V) cache.

        Projects h_cur (q_len = 1) once and writes (K_cur, V_cur) in-place into
        pre-allocated IncrementalLoopKVCache when provided (or tuple kv_cache).
        Backfill positions use K/V-only projection (2*d^2 weights/MACs = 4*d^2 FLOPs,
        skipping unused Q).
        """
        bsz = h_cur.size(0)
        if loop_cache is not None:
            if h_backfill is not None and h_backfill.size(1) > 0:
                k_bf, v_bf = self.project_kv(h_backfill)
                step_total = (
                    loop_cache.filled_len(loop_idx, layer_idx)
                    + h_backfill.size(1)
                    + h_cur.size(1)
                )
                loop_cache.append_kv(
                    loop_idx,
                    layer_idx,
                    k_bf,
                    v_bf,
                    min_capacity=step_total,
                )
            cur_qkv = self.qkv(h_cur).view(bsz, 1, 3, self.num_heads, self.head_dim)
            q_cur = cur_qkv[:, :, 0].transpose(1, 2)
            k_cur = cur_qkv[:, :, 1].transpose(1, 2)
            v_cur = cur_qkv[:, :, 2].transpose(1, 2)
            k_all, v_all = loop_cache.append_kv(loop_idx, layer_idx, k_cur, v_cur)
            if key_valid_mask is None:
                key_valid_mask = loop_cache.get_valid_slice(0, k_all.size(2))
        else:
            if h_backfill is not None and h_backfill.size(1) > 0:
                k_bf, v_bf = self.project_kv(h_backfill)
                if kv_cache is None:
                    kv_cache = (k_bf, v_bf)
                else:
                    kv_cache = (
                        torch.cat([kv_cache[0], k_bf], dim=2),
                        torch.cat([kv_cache[1], v_bf], dim=2),
                    )
            cur_qkv = self.qkv(h_cur).view(bsz, 1, 3, self.num_heads, self.head_dim)
            q_cur = cur_qkv[:, :, 0].transpose(1, 2)
            k_cur = cur_qkv[:, :, 1].transpose(1, 2)
            v_cur = cur_qkv[:, :, 2].transpose(1, 2)
            if kv_cache is None:
                k_all, v_all = k_cur, v_cur
            else:
                k_all = torch.cat([kv_cache[0], k_cur], dim=2)
                v_all = torch.cat([kv_cache[1], v_cur], dim=2)

        attn_out = self._masked_single_query_sdpa(
            q_cur,
            k_all,
            v_all,
            key_valid_mask=key_valid_mask,
            active_query_mask=active_query_mask,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
        return self.o_proj(attn_out), (k_all, v_all)


class SwiGLUFFN(nn.Module):
    """Compact operator FFN (freed from static encyclopedic memorization)."""

    def __init__(self, d_model: int, ffn_mult: float = 2.5) -> None:
        super().__init__()
        hidden = int(d_model * ffn_mult)
        hidden = ((hidden + 31) // 32) * 32
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class SharedCoreLayer(nn.Module):
    """Single physical Transformer operator layer reused across recurrent depth loops."""

    def __init__(self, d_model: int, num_heads: int, ffn_mult: float = 2.5) -> None:
        super().__init__()
        self.attn = CausalConceptSelfAttention(d_model, num_heads)
        self.ffn = SwiGLUFFN(d_model, ffn_mult=ffn_mult)

    def forward(
        self,
        x: torch.Tensor,
        mod_params: Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        key_valid_mask: Optional[torch.Tensor] = None,
        precomputed_attn_mask: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        gamma_a, beta_a, alpha_a, gamma_f, beta_f, alpha_f = mod_params
        h = ada_rms_norm(x, gamma_a, beta_a)
        x = x + alpha_a.to(x.dtype) * self.attn(
            h,
            key_valid_mask=key_valid_mask,
            precomputed_attn_mask=precomputed_attn_mask,
        ).to(x.dtype)
        h2 = ada_rms_norm(x, gamma_f, beta_f)
        x = x + alpha_f.to(x.dtype) * self.ffn(h2).to(x.dtype)
        return x

    def forward_single_step(
        self,
        x_cur: torch.Tensor,
        x_prefix: torch.Tensor,
        mod_params: Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        key_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Incremental single-concept execution reading historical prefix states."""
        gamma_a, beta_a, alpha_a, gamma_f, beta_f, alpha_f = mod_params
        h_cur = ada_rms_norm(x_cur, gamma_a, beta_a)
        h_prefix = ada_rms_norm(x_prefix, gamma_a, beta_a)
        x_cur = x_cur + alpha_a.to(x_cur.dtype) * self.attn.forward_single_query(
            h_cur, h_prefix, key_valid_mask=key_valid_mask
        ).to(x_cur.dtype)
        h2 = ada_rms_norm(x_cur, gamma_f, beta_f)
        x_cur = x_cur + alpha_f.to(x_cur.dtype) * self.ffn(h2).to(x_cur.dtype)
        return x_cur

    def forward_cached_step(
        self,
        x_cur: torch.Tensor,
        mod_params: Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        x_backfill: Optional[torch.Tensor] = None,
        loop_cache: Optional[IncrementalLoopKVCache] = None,
        loop_idx: int = 0,
        layer_idx: int = 0,
        key_valid_mask: Optional[torch.Tensor] = None,
        active_query_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Incremental single-concept execution with true per-(loop, layer) K/V cache."""
        gamma_a, beta_a, alpha_a, gamma_f, beta_f, alpha_f = mod_params
        h_cur = ada_rms_norm(x_cur, gamma_a, beta_a)
        h_bf = (
            ada_rms_norm(x_backfill, gamma_a, beta_a)
            if (x_backfill is not None and x_backfill.size(1) > 0)
            else None
        )
        attn_out, next_cache = self.attn.forward_cached_step(
            h_cur,
            kv_cache=kv_cache,
            h_backfill=h_bf,
            loop_cache=loop_cache,
            loop_idx=loop_idx,
            layer_idx=layer_idx,
            key_valid_mask=key_valid_mask,
            active_query_mask=active_query_mask,
        )
        x_cur = x_cur + alpha_a.to(x_cur.dtype) * attn_out.to(x_cur.dtype)
        h2 = ada_rms_norm(x_cur, gamma_f, beta_f)
        x_cur = x_cur + alpha_f.to(x_cur.dtype) * self.ffn(h2).to(x_cur.dtype)
        return x_cur, next_cache


@dataclass
class RecurrentOutput:
    """Outputs and adaptive compute metrics from LoopedReasoningCore.

    Counter unit & scope semantics:
      - q_projected_positions: cumulative active query time-columns per layer
        (where at least one batch item ran loop k).
      - q_projected_sample_positions: cumulative full-width B * time-columns
        sample-positions passed through QKV projection per layer.
      - active_concept_steps / memory_query_count: per-call active (b, c)
        sample-concept evaluations / PKM queries; cumulative_* fields track
        running totals across streaming calls.
      - total_kv_cache_positions / logical_kv_bytes vs allocated_kv_positions /
        allocated_kv_bytes: logical filled prefix L_k vs physically reserved
        paged buffer capacity.
    """

    latent_out: torch.Tensor  # [B, C, d_model] probability-weighted latent output
    step_probs: torch.Tensor  # [B, C, K_max] normalized halting distribution p^(1:K)
    expected_steps: torch.Tensor  # [B, C] continuous expected ponder steps
    executed_steps: int  # outer physical loop iterations executed
    mem_balance_loss: torch.Tensor  # scalar aggregated PKM balance loss
    last_retrieved_indices: Optional[torch.Tensor]  # [B, C, H_m, top_k]
    active_concept_steps: int = 0  # per-call active (b, c) sample-concept evaluations
    memory_query_count: int = 0  # per-call active (b, c) PKM queries issued
    per_step_active_counts: Optional[List[int]] = None  # active (b, c) count per loop
    mem_addressing_loss: Optional[torch.Tensor] = None  # factorized addressing NLL across loops
    mem_natural_hit_mask: Optional[torch.Tensor] = None  # [B, S_ov] pre-override natural hits
    per_step_cache_lengths: Optional[List[int]] = None  # L_k = max({i | N_i >= k} U {0}) per loop
    total_kv_cache_positions: int = 0  # sum_k L_k logical K/V time-columns per layer
    backfill_kv_positions: int = 0  # cumulative K/V-only backfill time-columns per layer
    q_projected_positions: int = 0  # cumulative active query time-columns per layer
    q_projected_sample_positions: int = 0  # cumulative B * time-columns projected by QKV per layer
    call_q_projected_positions: int = 0  # per-call active query time-columns per layer
    call_q_projected_sample_positions: int = 0  # per-call B * time-columns projected by QKV per layer
    call_backfill_kv_positions: int = 0  # per-call K/V-only backfill time-columns per layer
    cumulative_active_concept_steps: int = 0  # cumulative active (b, c) concept-steps across stream
    cumulative_memory_query_count: int = 0  # cumulative PKM queries across stream
    allocated_kv_positions: int = 0  # physical reserved K/V positions per layer (0 in batch mode)
    allocated_kv_bytes: int = 0  # physical allocated K+V buffer bytes (0 in batch mode)
    logical_kv_bytes: int = 0  # logical K+V bytes for active prefix lengths L_k
    cache: Optional[IncrementalLoopKVCache] = None  # persistent streaming K/V cache
    applied_use_adaptive_halting: bool = False
    applied_physical_early_exit: bool = False
    per_step_col_active: Optional[torch.Tensor] = None  # [K_max, C] bool active time-columns
    per_step_p1_sums: Optional[torch.Tensor] = None  # [K_max, H_m, M] float32
    per_step_p2_sums: Optional[torch.Tensor] = None  # [K_max, H_m, M] float32
    per_step_q_counts: Optional[torch.Tensor] = None  # [K_max] float32
    per_step_addr_sums: Optional[torch.Tensor] = None  # [K_max] float32
    per_step_addr_counts: Optional[torch.Tensor] = None  # [K_max] float32


class LoopedReasoningCore(nn.Module):
    """Weight-tied recurrent Transformer core with Geometric Hazard Ponder Gate.

    Iterates directly in continuous d_model latent space for up to max_loops passes
    without projecting intermediate thoughts through a discrete vocabulary softmax.
    Once a concept halts, its latent state is frozen across all subsequent loops
    and excluded from external memory queries.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        num_core_layers: int = 2,
        max_loops: int = 8,
        ffn_mult: float = 2.5,
        halt_eps: float = 0.05,
        prior_mean_steps: float = 3.0,
        external_memory: Optional[ProductKeyExternalMemory] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_core_layers = num_core_layers
        self.max_loops = max_loops
        self.halt_eps = halt_eps
        self.external_memory = external_memory
        self.memory_layer_idx = num_core_layers // 2

        # Input injection residual anchor (prevents deep recurrent drift / vanishing grad)
        self.input_inj = nn.Linear(d_model, d_model, bias=False)

        # Shared physical layers
        self.layers = nn.ModuleList(
            [
                SharedCoreLayer(d_model, num_heads, ffn_mult=ffn_mult)
                for _ in range(num_core_layers)
            ]
        )

        # Loop-step embedding & AdaLN-Zero modulator:
        # Produces 6 vectors per physical layer + 1 input-injection gate = (6*L + 1) * d_model
        self.step_embed = nn.Embedding(max_loops, d_model)
        self.step_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, (6 * num_core_layers + 1) * d_model),
        )
        nn.init.zeros_(self.step_mlp[-1].weight)
        nn.init.zeros_(self.step_mlp[-1].bias)
        with torch.no_grad():
            bias_view = self.step_mlp[-1].bias.view(6 * num_core_layers + 1, d_model)
            for l_idx in range(num_core_layers):
                bias_view[6 * l_idx + 2].fill_(0.2)  # alpha_attn
                bias_view[6 * l_idx + 5].fill_(0.2)  # alpha_ffn

        self.out_norm = RMSNorm(d_model)
        self.halt_head = nn.Linear(d_model, 1)
        init_hazard = min(max(1.0 / max(prior_mean_steps, 1.05), 0.05), 0.95)
        init_bias = math.log(init_hazard / (1.0 - init_hazard))
        nn.init.normal_(self.halt_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.halt_head.bias, init_bias)
        self._core_uid: int = next(_CORE_UID_COUNTER)
        self._weight_generation: int = 0
        self._cached_step_mods: Optional[Tuple[Tuple[object, ...], torch.Tensor]] = None
        self.register_load_state_dict_post_hook(_invalidate_step_cache_post_hook)

    def create_incremental_cache(self, page_size: int = 64) -> IncrementalLoopKVCache:
        """Create a persistent pre-allocated / paged K/V cache for streaming inference."""
        return IncrementalLoopKVCache(
            max_loops=self.max_loops,
            num_core_layers=self.num_core_layers,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            d_model=self.d_model,
            page_size=page_size,
        )

    def invalidate_step_cache(self) -> None:
        """Clear cached step_mlp modulation table and bump stream weight generation."""
        self._cached_step_mods = None
        self._weight_generation += 1

    def train(self, mode: bool = True) -> "LoopedReasoningCore":
        self._cached_step_mods = None
        if mode:
            self._weight_generation += 1
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):  # type: ignore[no-untyped-def]
        self._cached_step_mods = None
        self._weight_generation += 1
        return super()._apply(fn, *args, **kwargs)

    def _cache_binding_signature(self) -> Tuple[object, ...]:
        """Return instance + weight/memory generation + parameter version signature."""
        param_versions: List[Tuple[int, int]] = []
        for p in self.parameters():
            ver = 0 if p.is_inference() else int(p._version)
            param_versions.append((p.data_ptr(), ver))
        mem_gen = (
            int(getattr(self.external_memory, "_memory_generation", 0))
            if self.external_memory is not None
            else 0
        )
        return (self._core_uid, self._weight_generation, mem_gen, tuple(param_versions))

    def _step_cache_signature(
        self, device: torch.device, dtype: torch.dtype
    ) -> Optional[Tuple[object, ...]]:
        """Return cache signature when all step parameters track version counters.

        Parameters constructed inside torch.inference_mode() lack version counters;
        returning None falls back safely to single-call precomputation (still 1
        batched step_mlp invocation per forward_incremental call, zero stale cache).
        """
        p_emb = self.step_embed.weight
        l0 = self.step_mlp[0]
        l2 = self.step_mlp[2]
        assert isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)
        tracked_tensors = [p_emb, l0.weight, l2.weight]
        if l0.bias is not None:
            tracked_tensors.append(l0.bias)
        if l2.bias is not None:
            tracked_tensors.append(l2.bias)
        if any(t.is_inference() for t in tracked_tensors):
            return None
        try:
            return (
                p_emb.data_ptr(),
                p_emb._version,
                l0.weight.data_ptr(),
                l0.weight._version,
                l0.bias.data_ptr() if l0.bias is not None else 0,
                l0.bias._version if l0.bias is not None else 0,
                l2.weight.data_ptr(),
                l2.weight._version,
                l2.bias.data_ptr() if l2.bias is not None else 0,
                l2.bias._version if l2.bias is not None else 0,
                str(device),
                str(dtype),
                torch.is_autocast_enabled(),
                torch.is_autocast_cpu_enabled(),
            )
        except RuntimeError:
            return None

    def _get_step_modulations(
        self, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Precompute [max_loops, 6 * num_core_layers + 1, d_model] step modulations once.

        During training, executes a single batched step_mlp pass per forward() call.
        During eval / forward_incremental with version-tracked weights, caches and reuses
        the table across calls; under inference-tensor construction, precomputes once per call.
        """
        num_slots = 6 * self.num_core_layers + 1
        can_cache = (not self.training) and (not torch.is_grad_enabled())
        sig: Optional[Tuple[object, ...]] = None
        if can_cache:
            sig = self._step_cache_signature(device=device, dtype=dtype)
            if (
                sig is not None
                and self._cached_step_mods is not None
                and self._cached_step_mods[0] == sig
            ):
                return self._cached_step_mods[1]

        step_ids = torch.arange(self.max_loops, device=device, dtype=torch.long)
        mods = self.step_mlp(self.step_embed(step_ids)).view(
            self.max_loops, num_slots, self.d_model
        )
        if can_cache and sig is not None:
            self._cached_step_mods = (sig, mods.detach())
        return mods

    def forward(
        self,
        z0: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        allow_early_exit: Optional[bool] = None,
        target_slots: Optional[torch.Tensor] = None,
        addressing_concept_mask: Optional[torch.Tensor] = None,
        use_adaptive_halting: Optional[bool] = None,
        physical_early_exit: Optional[bool] = None,
    ) -> RecurrentOutput:
        with _guard_no_grad_autocast_cache():
            return self._forward_batch_impl(
                z0=z0,
                valid_mask=valid_mask,
                slot_overrides=slot_overrides,
                allow_early_exit=allow_early_exit,
                target_slots=target_slots,
                addressing_concept_mask=addressing_concept_mask,
                use_adaptive_halting=use_adaptive_halting,
                physical_early_exit=physical_early_exit,
            )

    def _forward_batch_impl(
        self,
        z0: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        allow_early_exit: Optional[bool] = None,
        target_slots: Optional[torch.Tensor] = None,
        addressing_concept_mask: Optional[torch.Tensor] = None,
        use_adaptive_halting: Optional[bool] = None,
        physical_early_exit: Optional[bool] = None,
    ) -> RecurrentOutput:
        """Execute continuous latent rollout across 1..max_loops passes."""
        if use_adaptive_halting is None:
            use_adaptive_halting = (
                (not self.training)
                if allow_early_exit is None
                else bool(allow_early_exit)
            )
        if physical_early_exit is None:
            if allow_early_exit is not None:
                physical_early_exit = bool(allow_early_exit) and bool(
                    use_adaptive_halting
                )
            else:
                physical_early_exit = (not self.training) and bool(use_adaptive_halting)
        else:
            physical_early_exit = bool(physical_early_exit) and bool(
                use_adaptive_halting
            )

        bsz, seq_c, d = z0.shape
        device = z0.device
        dtype = z0.dtype

        if self.external_memory is not None:
            if target_slots is not None:
                self.external_memory._validate_slot_indices(target_slots, "target_slots")
            if slot_overrides is not None:
                self.external_memory._validate_slot_indices(
                    slot_overrides[0], "slot_overrides[0]"
                )

        if valid_mask is None:
            valid_mask_b = torch.ones(bsz, seq_c, dtype=torch.bool, device=device)
        else:
            if valid_mask.dim() != 2 or tuple(valid_mask.shape) != (bsz, seq_c):
                raise ValueError(
                    f"valid_mask shape {tuple(valid_mask.shape)} must match z0[:2] {(bsz, seq_c)}."
                )
            valid_mask_b = valid_mask.bool()

        z0_clean = torch.where(
            valid_mask_b.unsqueeze(-1), z0, torch.zeros_like(z0)
        )
        inj_anchor = self.input_inj(z0_clean).to(dtype)
        state = z0_clean
        all_step_mods = self._get_step_modulations(device=device, dtype=dtype)

        survival = torch.where(
            valid_mask_b,
            torch.ones(bsz, seq_c, device=device, dtype=dtype),
            torch.zeros(bsz, seq_c, device=device, dtype=dtype),
        )
        still_running = valid_mask_b.clone()

        shared_attn_mask: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if valid_mask is not None and CausalConceptSelfAttention._has_internal_or_left_padding(
            valid_mask_b
        ):
            shared_attn_mask = CausalConceptSelfAttention._build_causal_key_mask(
                seq_c, valid_mask_b
            )

        step_states: List[torch.Tensor] = []
        step_probs_list: List[torch.Tensor] = []
        mem_losses: List[torch.Tensor] = []
        addr_losses: List[torch.Tensor] = []
        natural_hits: Optional[torch.Tensor] = None
        final_indices_flat: Optional[torch.Tensor] = None

        per_step_col_active = torch.zeros(
            self.max_loops, seq_c, dtype=torch.bool, device=device
        )
        if self.external_memory is not None:
            hm = self.external_memory.num_heads
            msz = self.external_memory.sub_size
            p1_sums_list: List[torch.Tensor] = [
                torch.zeros(hm, msz, dtype=torch.float32, device=device)
                for _ in range(self.max_loops)
            ]
            p2_sums_list: List[torch.Tensor] = [
                torch.zeros(hm, msz, dtype=torch.float32, device=device)
                for _ in range(self.max_loops)
            ]
        else:
            p1_sums_list = []
            p2_sums_list = []
        q_counts_list: List[float] = [0.0 for _ in range(self.max_loops)]
        addr_sums_list: List[torch.Tensor] = [
            torch.zeros((), dtype=torch.float32, device=device)
            for _ in range(self.max_loops)
        ]
        addr_counts_list: List[float] = [0.0 for _ in range(self.max_loops)]

        executed_steps = 0
        active_concept_steps = 0
        memory_query_count = 0
        per_step_active_counts: List[int] = []
        per_step_cache_lengths: List[int] = []
        q_projected_positions = 0
        q_projected_sample_positions = 0

        for k in range(self.max_loops):
            active = still_running & valid_mask_b
            num_active = int(active.sum().item())
            if physical_early_exit and k > 0 and num_active == 0:
                break

            executed_steps = k + 1
            active_concept_steps += num_active
            per_step_active_counts.append(num_active)
            if num_active > 0 and seq_c > 0:
                any_c = active.any(dim=0)
                per_step_col_active[k] = any_c
                if self.num_core_layers > 0:
                    l_k = int(any_c.nonzero(as_tuple=False)[-1].item()) + 1
                    q_k = int(any_c.sum().item())
                    q_projected_sample_positions += bsz * seq_c
                else:
                    l_k = 0
                    q_k = 0
            else:
                l_k = 0
                q_k = 0
            per_step_cache_lengths.append(l_k)
            q_projected_positions += q_k
            active_3d = active.unsqueeze(-1)

            mod_raw = all_step_mods[k]
            inj_gate = torch.sigmoid(mod_raw[-1]).view(1, 1, d).to(dtype)

            # Freeze halted and invalid positions strictly at their converged state
            if num_active > 0:
                cur = torch.where(active_3d, state + inj_gate * inj_anchor, state)
            else:
                cur = state

            for l_idx, layer in enumerate(self.layers):
                if num_active > 0:
                    base = 6 * l_idx
                    layer_mods = tuple(
                        mod_raw[base + offset].view(1, 1, d) for offset in range(6)
                    )
                    layer_out = layer(
                        cur,
                        layer_mods,  # type: ignore[arg-type]
                        key_valid_mask=None,
                        precomputed_attn_mask=shared_attn_mask,
                    )
                    cur = torch.where(active_3d, layer_out.to(cur.dtype), cur)

                if (
                    self.external_memory is not None
                    and l_idx == self.memory_layer_idx
                    and num_active > 0
                ):
                    b_idx, c_idx = active.nonzero(as_tuple=True)
                    flat_pos = b_idx * seq_c + c_idx
                    packed_cur = cur[b_idx, c_idx].unsqueeze(0)  # [1, N_active, d]
                    packed_addr_mask = (
                        addressing_concept_mask[b_idx, c_idx].unsqueeze(0)
                        if addressing_concept_mask is not None
                        else None
                    )
                    mem_out = self.external_memory(
                        packed_cur,
                        slot_overrides=slot_overrides,
                        target_slots=target_slots,
                        query_batch_indices=b_idx.unsqueeze(0),
                        unpacked_query_layout=(bsz, seq_c, flat_pos),
                        addressing_mask=packed_addr_mask,
                    )
                    memory_query_count += mem_out.active_queries
                    mem_losses.append(mem_out.balance_loss)
                    if mem_out.p1_sum is not None and mem_out.p2_sum is not None:
                        p1_sums_list[k] = mem_out.p1_sum
                        p2_sums_list[k] = mem_out.p2_sum
                        q_counts_list[k] = float(mem_out.active_queries)
                    if (
                        mem_out.addressing_loss is not None
                        and mem_out.eligible_addressing_queries > 0
                    ):
                        addr_losses.append(mem_out.addressing_loss)
                        if (
                            mem_out.addressing_nll_sum is not None
                            and mem_out.eligible_addressing_samples > 0
                        ):
                            addr_sums_list[k] = mem_out.addressing_nll_sum
                            addr_counts_list[k] = float(
                                mem_out.eligible_addressing_samples
                            )
                    if mem_out.natural_hit_mask is not None:
                        natural_hits = (
                            mem_out.natural_hit_mask
                            if natural_hits is None
                            else (natural_hits | mem_out.natural_hit_mask)
                        )

                    flat_cur = cur.reshape(bsz * seq_c, d).clone()
                    flat_cur.index_copy_(
                        0, flat_pos, mem_out.hidden_states.squeeze(0).to(flat_cur.dtype)
                    )
                    cur = flat_cur.view(bsz, seq_c, d)

                    if final_indices_flat is None:
                        final_indices_flat = torch.zeros(
                            bsz * seq_c,
                            self.external_memory.num_heads,
                            self.external_memory.top_k,
                            dtype=torch.long,
                            device=device,
                        )
                    final_indices_flat = final_indices_flat.clone()
                    mem_indices_flat = mem_out.retrieved_indices.view(
                        bsz * seq_c,
                        self.external_memory.num_heads,
                        self.external_memory.top_k,
                    )
                    final_indices_flat.index_copy_(
                        0, flat_pos, mem_indices_flat.index_select(0, flat_pos)
                    )

            if num_active > 0:
                normed = self.out_norm(cur).to(state.dtype)
                state = torch.where(active_3d, normed, state)
            step_states.append(state)

            pad_p0 = (
                (~valid_mask_b).to(dtype)
                if k == 0
                else torch.zeros(bsz, seq_c, device=device, dtype=dtype)
            )

            if k == self.max_loops - 1:
                p_k = (
                    torch.where(still_running, survival, torch.zeros_like(survival))
                    + pad_p0
                )
                survival = torch.zeros_like(survival)
                still_running = torch.zeros_like(still_running)
                step_probs_list.append(p_k)
            else:
                if num_active > 0:
                    hazard_k = torch.sigmoid(
                        self.halt_head(state).squeeze(-1).float()
                    ).to(dtype)
                else:
                    hazard_k = torch.ones(bsz, seq_c, device=device, dtype=dtype)
                cand_survival = survival * (1.0 - hazard_k)

                if use_adaptive_halting:
                    halts_now = still_running & (cand_survival < self.halt_eps)
                else:
                    halts_now = torch.zeros_like(still_running)

                p_k = (
                    torch.where(
                        ~still_running,
                        torch.zeros_like(survival),
                        torch.where(halts_now, survival, survival * hazard_k),
                    )
                    + pad_p0
                )
                survival = torch.where(
                    (~still_running) | halts_now,
                    torch.zeros_like(survival),
                    cand_survival,
                )
                still_running = still_running & (~halts_now)
                step_probs_list.append(p_k)

                if physical_early_exit and not bool(still_running.any()):
                    break

        num_done = len(step_probs_list)
        if num_done < self.max_loops:
            zero_prob = torch.zeros(bsz, seq_c, device=device, dtype=dtype)
            for _ in range(self.max_loops - num_done):
                step_probs_list.append(zero_prob)

        step_probs = torch.stack(step_probs_list, dim=-1)  # [B, C, K_max]
        stacked_states = torch.stack(step_states, dim=2)  # [B, C, num_done, d]
        active_probs = step_probs[:, :, :num_done].unsqueeze(-1)
        latent_out = (stacked_states * active_probs).sum(dim=2)  # [B, C, d]
        latent_out = torch.where(
            valid_mask_b.unsqueeze(-1), latent_out, torch.zeros_like(latent_out)
        )

        step_numbers = torch.arange(
            1, self.max_loops + 1, device=device, dtype=dtype
        ).view(1, 1, self.max_loops)
        expected_steps = (step_probs * step_numbers).sum(dim=-1)  # [B, C]

        zero_grad_anchor = (
            z0_clean.float().sum() * 0.0
            + self.input_inj.weight.reshape(-1)[0].float() * 0.0
            + (
                self.external_memory.sub_keys_1.reshape(-1)[0].float() * 0.0
                if self.external_memory is not None
                else 0.0
            )
        )

        if mem_losses:
            mem_balance = torch.stack(mem_losses).mean()
        else:
            mem_balance = zero_grad_anchor

        eff_targets = (
            target_slots
            if target_slots is not None
            else (slot_overrides[0] if slot_overrides is not None else None)
        )
        if addr_losses:
            mem_addr_loss: Optional[torch.Tensor] = torch.stack(addr_losses).mean()
        elif eff_targets is not None:
            mem_addr_loss = zero_grad_anchor
        else:
            mem_addr_loss = None

        if natural_hits is None and eff_targets is not None:
            natural_hits = torch.zeros_like(eff_targets, dtype=torch.bool)

        if self.external_memory is not None:
            if final_indices_flat is None:
                last_indices: Optional[torch.Tensor] = torch.zeros(
                    bsz,
                    seq_c,
                    self.external_memory.num_heads,
                    self.external_memory.top_k,
                    dtype=torch.long,
                    device=device,
                )
            else:
                last_indices = final_indices_flat.view(
                    bsz,
                    seq_c,
                    self.external_memory.num_heads,
                    self.external_memory.top_k,
                )
        else:
            last_indices = None

        total_kv_cache_pos = sum(per_step_cache_lengths)
        backfill_kv_pos = max(total_kv_cache_pos - q_projected_positions, 0)
        kv_elem_bytes = z0.element_size()
        if self.num_core_layers > 0:
            kv_elem_bytes = F.linear(
                torch.empty(0, self.d_model, device=device, dtype=dtype),
                self.layers[0].attn.qkv.weight[:1],
            ).element_size()
        logical_bytes = (
            2
            * bsz
            * self.num_core_layers
            * self.num_heads
            * self.head_dim
            * total_kv_cache_pos
            * kv_elem_bytes
        )

        return RecurrentOutput(
            latent_out=latent_out,
            step_probs=step_probs,
            expected_steps=expected_steps,
            executed_steps=executed_steps,
            mem_balance_loss=mem_balance,
            last_retrieved_indices=last_indices,
            active_concept_steps=active_concept_steps,
            memory_query_count=memory_query_count,
            per_step_active_counts=per_step_active_counts,
            mem_addressing_loss=mem_addr_loss,
            mem_natural_hit_mask=natural_hits,
            per_step_cache_lengths=per_step_cache_lengths,
            total_kv_cache_positions=total_kv_cache_pos,
            backfill_kv_positions=backfill_kv_pos,
            q_projected_positions=q_projected_positions,
            q_projected_sample_positions=q_projected_sample_positions,
            call_q_projected_positions=q_projected_positions,
            call_q_projected_sample_positions=q_projected_sample_positions,
            call_backfill_kv_positions=backfill_kv_pos,
            cumulative_active_concept_steps=active_concept_steps,
            cumulative_memory_query_count=memory_query_count,
            allocated_kv_positions=0,
            allocated_kv_bytes=0,
            logical_kv_bytes=logical_bytes,
            applied_use_adaptive_halting=bool(use_adaptive_halting),
            applied_physical_early_exit=bool(physical_early_exit),
            per_step_col_active=per_step_col_active,
            per_step_p1_sums=(
                torch.stack(p1_sums_list, dim=0) if p1_sums_list else None
            ),
            per_step_p2_sums=(
                torch.stack(p2_sums_list, dim=0) if p2_sums_list else None
            ),
            per_step_q_counts=torch.tensor(
                q_counts_list, dtype=torch.float32, device=device
            ),
            per_step_addr_sums=torch.stack(addr_sums_list, dim=0),
            per_step_addr_counts=torch.tensor(
                addr_counts_list, dtype=torch.float32, device=device
            ),
        )

    @torch.no_grad()
    def forward_incremental(
        self,
        z0: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        cache: Optional[IncrementalLoopKVCache] = None,
    ) -> RecurrentOutput:
        """Concept-by-concept incremental execution with demand-paged K/V cache.

        Projects each active concept's (Q, K, V) once per executed loop step, backfills
        earlier-halted historical positions with K/V-only projection (skipping unused Q),
        masks invalid padding positions across streaming calls, validates precision /
        execution mode / model weight binding pre-flight, and rolls back metadata on error.
        Disables autocast weight caching during no-grad execution so outer AMP training
        scopes never cache non-differentiable cast weights.
        """
        prev_cache = torch.is_autocast_cache_enabled()
        torch.set_autocast_cache_enabled(False)
        try:
            return self._forward_incremental_impl(
                z0=z0, valid_mask=valid_mask, cache=cache
            )
        finally:
            torch.set_autocast_cache_enabled(prev_cache)

    def _forward_incremental_impl(
        self,
        z0: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        cache: Optional[IncrementalLoopKVCache] = None,
    ) -> RecurrentOutput:
        if z0.dim() != 3 or z0.size(2) != self.d_model:
            raise ValueError(
                f"Expected z0 of shape [B, C, {self.d_model}], got {tuple(z0.shape)}."
            )
        bsz, seq_c, d = z0.shape
        device = z0.device
        dtype = z0.dtype

        if valid_mask is None:
            valid_mask_b = torch.ones(bsz, seq_c, dtype=torch.bool, device=device)
        else:
            if valid_mask.dim() != 2 or tuple(valid_mask.shape) != (bsz, seq_c):
                raise ValueError(
                    f"valid_mask shape {tuple(valid_mask.shape)} must match z0[:2] {(bsz, seq_c)}."
                )
            if valid_mask.device != device:
                raise ValueError(
                    f"valid_mask device {valid_mask.device} must match z0 device {device}."
                )
            valid_mask_b = valid_mask.bool()

        if self.num_core_layers > 0:
            kv_dtype = F.linear(
                torch.empty(0, self.d_model, device=device, dtype=dtype),
                self.layers[0].attn.qkv.weight[:1],
            ).dtype
        else:
            kv_dtype = dtype
        in_inference_mode = torch.is_inference_mode_enabled()
        owner_sig = self._cache_binding_signature()

        if cache is None:
            cache = self.create_incremental_cache()
        else:
            expected_cfg = (
                self.max_loops,
                self.num_core_layers,
                self.num_heads,
                self.head_dim,
                self.d_model,
            )
            actual_cfg = (
                cache.max_loops,
                cache.num_core_layers,
                cache.num_heads,
                cache.head_dim,
                cache.d_model,
            )
            if actual_cfg != expected_cfg:
                raise ValueError(
                    f"IncrementalLoopKVCache configuration {actual_cfg} does not match "
                    f"LoopedReasoningCore configuration {expected_cfg}."
                )
            if cache.has_state():
                if (
                    cache._owner_signature is not None
                    and cache._owner_signature != owner_sig
                ):
                    raise RuntimeError(
                        "IncrementalLoopKVCache is bound to a different LoopedReasoningCore "
                        "instance or an older weight generation (e.g. after load_state_dict). "
                        "Call cache.reset() or create_incremental_cache() and recompute prefix."
                    )
                if cache._batch_size is not None and (
                    cache._batch_size != bsz
                    or cache._device != device
                    or cache._input_dtype != dtype
                ):
                    raise ValueError(
                        f"IncrementalLoopKVCache batch/device/dtype mismatch: "
                        f"expected ({cache._batch_size}, {cache._device}, {cache._input_dtype}), "
                        f"got ({bsz}, {device}, {dtype})."
                    )
                if cache._kv_dtype is not None and cache._kv_dtype != kv_dtype:
                    raise ValueError(
                        f"IncrementalLoopKVCache projected K/V dtype mismatch across calls: "
                        f"cached K/V buffers use {cache._kv_dtype}, but current execution/autocast "
                        f"projects K/V in {kv_dtype}."
                    )
                if (
                    cache._allocated_in_inference_mode
                    or cache._has_inference_buffers()
                ) and not in_inference_mode:
                    raise RuntimeError(
                        "IncrementalLoopKVCache buffers were allocated inside torch.inference_mode() "
                        "and cannot be updated in-place outside torch.inference_mode()."
                    )

        z0_clean = torch.where(
            valid_mask_b.unsqueeze(-1), z0, torch.zeros_like(z0)
        )
        all_step_mods = self._get_step_modulations(device=device, dtype=dtype)

        snap_meta = cache._snapshot_metadata()
        snap_bufs = cache._snapshot_buffers()
        prev_q_pos = cache.q_projected_positions
        prev_q_sample_pos = cache.q_projected_sample_positions
        prev_bf_pos = cache.backfill_kv_positions

        try:
            start_c = cache.total_concepts
            if seq_c > 0:
                cache._owner_signature = owner_sig
                cache._batch_size = bsz
                cache._device = device
                cache._input_dtype = dtype
                cache._kv_dtype = kv_dtype
                if in_inference_mode:
                    cache._allocated_in_inference_mode = True
                cache.reserve(bsz, start_c + seq_c, device=device, dtype=dtype)

            out_latents: List[torch.Tensor] = []
            out_probs: List[torch.Tensor] = []
            out_expected: List[torch.Tensor] = []
            max_exec = 0
            total_active_steps = 0
            total_mem_queries = 0
            all_indices: List[torch.Tensor] = []
            per_step_active = [0 for _ in range(self.max_loops)]

            for c in range(seq_c):
                g_c = start_c + c
                z0_c = z0_clean[:, c : c + 1, :]  # [B, 1, d]
                valid_c = valid_mask_b[:, c : c + 1]  # [B, 1]
                cache.set_valid(g_c, valid_c)
                inj_c = self.input_inj(z0_c).to(dtype)
                state_c = z0_c

                survival_c = torch.where(
                    valid_c,
                    torch.ones(bsz, 1, device=device, dtype=dtype),
                    torch.zeros(bsz, 1, device=device, dtype=dtype),
                )
                running_c = valid_c.clone()

                c_step_states: List[torch.Tensor] = []
                c_step_probs: List[torch.Tensor] = []

                c_indices = (
                    torch.zeros(
                        bsz,
                        1,
                        self.external_memory.num_heads,
                        self.external_memory.top_k,
                        dtype=torch.long,
                        device=device,
                    )
                    if self.external_memory is not None
                    else None
                )

                for k in range(self.max_loops):
                    active_c = running_c & valid_c
                    n_act = int(active_c.sum().item())
                    if k > 0 and n_act == 0:
                        break

                    max_exec = max(max_exec, k + 1)
                    total_active_steps += n_act
                    per_step_active[k] += n_act
                    active_3d = active_c.unsqueeze(-1)

                    mod_raw = all_step_mods[k]
                    inj_gate = torch.sigmoid(mod_raw[-1]).view(1, 1, d).to(dtype)

                    cur_c = (
                        torch.where(active_3d, state_c + inj_gate * inj_c, state_c)
                        if n_act > 0
                        else state_c
                    )

                    for l_idx, layer in enumerate(self.layers):
                        if n_act > 0:
                            cached_len = cache.filled_len(k, l_idx)
                            x_backfill = (
                                cache.get_frozen_slice(cached_len, g_c)
                                if cached_len < g_c
                                else None
                            )
                            if l_idx == 0:
                                if cached_len < g_c:
                                    cache.backfill_kv_positions += g_c - cached_len
                                cache.q_projected_positions += 1
                                cache.q_projected_sample_positions += bsz
                            base = 6 * l_idx
                            layer_mods = tuple(
                                mod_raw[base + offset].view(1, 1, d)
                                for offset in range(6)
                            )
                            upd_c, _ = layer.forward_cached_step(
                                cur_c,
                                layer_mods,  # type: ignore[arg-type]
                                x_backfill=x_backfill,
                                loop_cache=cache,
                                loop_idx=k,
                                layer_idx=l_idx,
                                active_query_mask=active_c,
                            )
                            cur_c = torch.where(
                                active_3d, upd_c.to(cur_c.dtype), cur_c
                            )

                        if (
                            self.external_memory is not None
                            and l_idx == self.memory_layer_idx
                            and n_act > 0
                        ):
                            b_idx = (
                                active_c.squeeze(1).nonzero(as_tuple=False).squeeze(-1)
                            )
                            packed = cur_c[b_idx, 0].unsqueeze(0)
                            mem_out = self.external_memory(
                                packed,
                                query_batch_indices=b_idx.unsqueeze(0),
                                unpacked_query_layout=(bsz, 1, b_idx),
                            )
                            total_mem_queries += mem_out.active_queries
                            cur_c = cur_c.clone()
                            cur_c[b_idx, 0] = mem_out.hidden_states.squeeze(0).to(
                                cur_c.dtype
                            )
                            assert c_indices is not None
                            c_indices = c_indices.clone()
                            c_indices[b_idx, 0] = mem_out.retrieved_indices[b_idx, 0]

                    if n_act > 0:
                        state_c = torch.where(
                            active_3d, self.out_norm(cur_c).to(state_c.dtype), state_c
                        )
                    c_step_states.append(state_c)

                    pad_p0 = (
                        (~valid_c).to(dtype)
                        if k == 0
                        else torch.zeros(bsz, 1, device=device, dtype=dtype)
                    )
                    if k == self.max_loops - 1:
                        p_k = (
                            torch.where(
                                running_c, survival_c, torch.zeros_like(survival_c)
                            )
                            + pad_p0
                        )
                        survival_c = torch.zeros_like(survival_c)
                        running_c = torch.zeros_like(running_c)
                        c_step_probs.append(p_k)
                    else:
                        hazard_k = (
                            torch.sigmoid(
                                self.halt_head(state_c).squeeze(-1).float()
                            ).to(dtype)
                            if n_act > 0
                            else torch.ones(bsz, 1, device=device, dtype=dtype)
                        )
                        cand_surv = survival_c * (1.0 - hazard_k)
                        halts_now = running_c & (cand_surv < self.halt_eps)
                        p_k = (
                            torch.where(
                                ~running_c,
                                torch.zeros_like(survival_c),
                                torch.where(
                                    halts_now, survival_c, survival_c * hazard_k
                                ),
                            )
                            + pad_p0
                        )
                        survival_c = torch.where(
                            (~running_c) | halts_now,
                            torch.zeros_like(survival_c),
                            cand_surv,
                        )
                        running_c = running_c & (~halts_now)
                        c_step_probs.append(p_k)
                        if not bool(running_c.any()):
                            break

                cache.append_frozen(state_c)

                num_done = len(c_step_probs)
                while len(c_step_probs) < self.max_loops:
                    c_step_probs.append(torch.zeros(bsz, 1, device=device, dtype=dtype))

                probs_c = torch.stack(c_step_probs, dim=-1)  # [B, 1, K_max]
                states_c = torch.stack(c_step_states, dim=2)  # [B, 1, num_done, d]
                lat_c = (states_c * probs_c[:, :, :num_done].unsqueeze(-1)).sum(dim=2)
                lat_c = torch.where(
                    valid_c.unsqueeze(-1), lat_c, torch.zeros_like(lat_c)
                )
                step_nums = torch.arange(
                    1, self.max_loops + 1, device=device, dtype=dtype
                ).view(1, 1, self.max_loops)
                exp_c = (probs_c * step_nums).sum(dim=-1)

                out_latents.append(lat_c)
                out_probs.append(probs_c)
                out_expected.append(exp_c)
                if c_indices is not None:
                    all_indices.append(c_indices)

            cache.cumulative_active_concept_steps += total_active_steps
            cache.cumulative_memory_query_count += total_mem_queries

            cache_loops = max_exec
            if self.num_core_layers > 0:
                for k in range(self.max_loops):
                    if cache.filled_len(k, 0) > 0:
                        cache_loops = max(cache_loops, k + 1)
            step_cache_lens = cache.per_step_cache_lengths(cache_loops)
            total_kv_pos = sum(step_cache_lens)

            return RecurrentOutput(
                latent_out=(
                    torch.cat(out_latents, dim=1) if out_latents else z0_clean
                ),
                step_probs=(
                    torch.cat(out_probs, dim=1)
                    if out_probs
                    else torch.zeros(
                        bsz, 0, self.max_loops, device=device, dtype=dtype
                    )
                ),
                expected_steps=(
                    torch.cat(out_expected, dim=1)
                    if out_expected
                    else torch.zeros(bsz, 0, device=device, dtype=dtype)
                ),
                executed_steps=max_exec,
                mem_balance_loss=torch.zeros((), device=device, dtype=dtype),
                last_retrieved_indices=(
                    torch.cat(all_indices, dim=1) if all_indices else None
                ),
                active_concept_steps=total_active_steps,
                memory_query_count=total_mem_queries,
                per_step_active_counts=per_step_active[:max_exec],
                per_step_cache_lengths=step_cache_lens,
                total_kv_cache_positions=total_kv_pos,
                backfill_kv_positions=cache.backfill_kv_positions,
                q_projected_positions=cache.q_projected_positions,
                q_projected_sample_positions=cache.q_projected_sample_positions,
                call_q_projected_positions=cache.q_projected_positions - prev_q_pos,
                call_q_projected_sample_positions=(
                    cache.q_projected_sample_positions - prev_q_sample_pos
                ),
                call_backfill_kv_positions=cache.backfill_kv_positions - prev_bf_pos,
                cumulative_active_concept_steps=cache.cumulative_active_concept_steps,
                cumulative_memory_query_count=cache.cumulative_memory_query_count,
                allocated_kv_positions=cache.allocated_kv_positions(),
                allocated_kv_bytes=cache.allocated_kv_bytes(),
                logical_kv_bytes=cache.logical_kv_bytes(),
                cache=cache,
                applied_use_adaptive_halting=True,
                applied_physical_early_exit=True,
            )
        except BaseException:
            cache._restore_buffers(snap_bufs)
            cache._restore_metadata(snap_meta)
            raise
