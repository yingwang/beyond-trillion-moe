"""Pillar B: Weight-Tied Recurrent Depth & Continuous Latent-Space Reasoning Core.

Decouples sequential logical circuit depth from static parameter count via an
input-injected shared-weight Transformer stack modulated by step-conditioned
AdaLN-Zero and governed by a smooth Geometric Hazard adaptive ponder gate,
with exact post-halting latent state freezing, active-only external memory
query packing, and bit-accurate equivalence with incremental decoding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import ProductKeyExternalMemory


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_c, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_c, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, C, H, D_h]
        q = q.transpose(1, 2)  # [B, H, C, D_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Lower-triangular causal mask ensures concept c ONLY attends to c' <= c
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_c, self.d_model)
        return self.o_proj(attn_out)

    def forward_single_query(
        self, h_query: torch.Tensor, h_kv_prefix: torch.Tensor
    ) -> torch.Tensor:
        """Incremental single-concept causal query against prefix [0..c] representations.

        Args:
            h_query: [B, 1, d_model] normalized representation at current concept c.
            h_kv_prefix: [B, c + 1, d_model] normalized representations for 0..c.
        """
        bsz, prefix_len, _ = h_kv_prefix.shape
        q_all = self.qkv(h_query).view(bsz, 1, 3, self.num_heads, self.head_dim)
        q = q_all[:, :, 0].transpose(1, 2)  # [B, H, 1, D_h]

        kv_all = self.qkv(h_kv_prefix).view(
            bsz, prefix_len, 3, self.num_heads, self.head_dim
        )
        k = kv_all[:, :, 1].transpose(1, 2)  # [B, H, c+1, D_h]
        v = kv_all[:, :, 2].transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
        return self.o_proj(attn_out)

    def forward_cached_step(
        self,
        h_cur: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        h_backfill: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Incremental single-concept causal query using true projected (K, V) cache.

        Projects h_cur (q_len = 1) once and appends (K_cur, V_cur) to kv_cache. If any
        immediately preceding concepts halted at an earlier loop and were not yet projected
        at this (loop, layer), h_backfill projects their frozen states once before h_cur.
        """
        bsz = h_cur.size(0)
        if h_backfill is not None and h_backfill.size(1) > 0:
            bf_len = h_backfill.size(1)
            bf_qkv = self.qkv(h_backfill).view(
                bsz, bf_len, 3, self.num_heads, self.head_dim
            )
            k_bf = bf_qkv[:, :, 1].transpose(1, 2)
            v_bf = bf_qkv[:, :, 2].transpose(1, 2)
            if kv_cache is None:
                kv_cache = (k_bf, v_bf)
            else:
                kv_cache = (
                    torch.cat([kv_cache[0], k_bf], dim=2),
                    torch.cat([kv_cache[1], v_bf], dim=2),
                )

        cur_qkv = self.qkv(h_cur).view(bsz, 1, 3, self.num_heads, self.head_dim)
        q_cur = cur_qkv[:, :, 0].transpose(1, 2)  # [B, H, 1, D_h]
        k_cur = cur_qkv[:, :, 1].transpose(1, 2)  # [B, H, 1, D_h]
        v_cur = cur_qkv[:, :, 2].transpose(1, 2)  # [B, H, 1, D_h]

        if kv_cache is None:
            k_all, v_all = k_cur, v_cur
        else:
            k_all = torch.cat([kv_cache[0], k_cur], dim=2)
            v_all = torch.cat([kv_cache[1], v_cur], dim=2)

        attn_out = F.scaled_dot_product_attention(q_cur, k_all, v_all, is_causal=False)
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
    ) -> torch.Tensor:
        gamma_a, beta_a, alpha_a, gamma_f, beta_f, alpha_f = mod_params
        h = ada_rms_norm(x, gamma_a, beta_a)
        x = x + alpha_a.to(x.dtype) * self.attn(h).to(x.dtype)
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
    ) -> torch.Tensor:
        """Incremental single-concept execution reading historical prefix states."""
        gamma_a, beta_a, alpha_a, gamma_f, beta_f, alpha_f = mod_params
        h_cur = ada_rms_norm(x_cur, gamma_a, beta_a)
        h_prefix = ada_rms_norm(x_prefix, gamma_a, beta_a)
        x_cur = x_cur + alpha_a.to(x_cur.dtype) * self.attn.forward_single_query(
            h_cur, h_prefix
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
            h_cur, kv_cache=kv_cache, h_backfill=h_bf
        )
        x_cur = x_cur + alpha_a.to(x_cur.dtype) * attn_out.to(x_cur.dtype)
        h2 = ada_rms_norm(x_cur, gamma_f, beta_f)
        x_cur = x_cur + alpha_f.to(x_cur.dtype) * self.ffn(h2).to(x_cur.dtype)
        return x_cur, next_cache


@dataclass
class RecurrentOutput:
    """Outputs and adaptive compute metrics from LoopedReasoningCore."""

    latent_out: torch.Tensor  # [B, C, d_model] probability-weighted latent output
    step_probs: torch.Tensor  # [B, C, K_max] normalized halting distribution p^(1:K)
    expected_steps: torch.Tensor  # [B, C] continuous expected ponder steps
    executed_steps: int  # outer physical loop iterations executed
    mem_balance_loss: torch.Tensor  # scalar aggregated PKM balance loss
    last_retrieved_indices: Optional[torch.Tensor]  # [B, C, H_m, top_k]
    active_concept_steps: int = 0  # sum of active unhalted concepts executed across loops
    memory_query_count: int = 0  # actual active concept queries issued to external memory
    per_step_active_counts: Optional[List[int]] = None  # active concept count per loop
    mem_addressing_loss: Optional[torch.Tensor] = None  # factorized addressing NLL across loops
    mem_natural_hit_mask: Optional[torch.Tensor] = None  # [B, S_ov] pre-override natural hits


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
        self._cached_step_mods: Optional[Tuple[Tuple[object, ...], torch.Tensor]] = None

    def invalidate_step_cache(self) -> None:
        """Clear cached inference step_mlp modulation table."""
        self._cached_step_mods = None

    def train(self, mode: bool = True) -> "LoopedReasoningCore":
        self._cached_step_mods = None
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):  # type: ignore[no-untyped-def]
        self._cached_step_mods = None
        return super()._apply(fn, *args, **kwargs)

    def _step_cache_signature(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[object, ...]:
        p_emb = self.step_embed.weight
        l0 = self.step_mlp[0]
        l2 = self.step_mlp[2]
        assert isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)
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

    def _get_step_modulations(
        self, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Precompute [max_loops, 6 * num_core_layers + 1, d_model] step modulations once.

        During training, executes a single batched step_mlp pass per forward() call.
        During eval / forward_incremental with frozen weights, caches and reuses the table.
        """
        num_slots = 6 * self.num_core_layers + 1
        can_cache = (not self.training) and (not torch.is_grad_enabled())
        if can_cache:
            sig = self._step_cache_signature(device=device, dtype=dtype)
            if self._cached_step_mods is not None and self._cached_step_mods[0] == sig:
                return self._cached_step_mods[1]

        step_ids = torch.arange(self.max_loops, device=device, dtype=torch.long)
        mods = self.step_mlp(self.step_embed(step_ids)).view(
            self.max_loops, num_slots, self.d_model
        )
        if can_cache:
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
        """Execute continuous latent rollout across 1..max_loops passes.

        Args:
            z0: [B, C, d_model] initial concept sequence vectors.
            valid_mask: Optional [B, C] boolean mask of valid concepts.
            slot_overrides: Optional dynamic slot table passed to external memory.
            allow_early_exit: Shorthand controlling both adaptive halting and physical
                loop break when use_adaptive_halting / physical_early_exit are omitted.
            target_slots: Optional [B, S_ov] target slots for factorized addressing loss.
            addressing_concept_mask: Optional [B, C] or [B, C, S_ov] causal pre-answer mask
                restricting addressing supervision and natural_hit_mask strictly to concepts
                closed at or before fact_target_positions.
            use_adaptive_halting: Logical halting rule (freezes state & skips memory queries
                once survival S^(k) < halt_eps). Defaults to allow_early_exit (or not training).
            physical_early_exit: Physical outer-loop termination once all items halt. Setting
                use_adaptive_halting=True, physical_early_exit=False runs all max_loops as an
                exact full-loop logical-freeze reference matching early-exit & incremental paths.
        """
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

        if valid_mask is None:
            valid_mask_b = torch.ones(bsz, seq_c, dtype=torch.bool, device=device)
        else:
            valid_mask_b = valid_mask.bool()

        inj_anchor = self.input_inj(z0).to(dtype)
        state = z0
        all_step_mods = self._get_step_modulations(device=device, dtype=dtype)

        survival = torch.where(
            valid_mask_b,
            torch.ones(bsz, seq_c, device=device, dtype=dtype),
            torch.zeros(bsz, seq_c, device=device, dtype=dtype),
        )
        still_running = valid_mask_b.clone()

        step_states: List[torch.Tensor] = []
        step_probs_list: List[torch.Tensor] = []
        mem_losses: List[torch.Tensor] = []
        addr_losses: List[torch.Tensor] = []
        natural_hits: Optional[torch.Tensor] = None
        final_indices_flat: Optional[torch.Tensor] = None

        executed_steps = 0
        active_concept_steps = 0
        memory_query_count = 0
        per_step_active_counts: List[int] = []

        for k in range(self.max_loops):
            active = still_running & valid_mask_b
            num_active = int(active.sum().item())
            if physical_early_exit and k > 0 and num_active == 0:
                break

            executed_steps = k + 1
            active_concept_steps += num_active
            per_step_active_counts.append(num_active)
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
                    layer_out = layer(cur, layer_mods)  # type: ignore[arg-type]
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
                    if (
                        mem_out.addressing_loss is not None
                        and mem_out.eligible_addressing_queries > 0
                    ):
                        addr_losses.append(mem_out.addressing_loss)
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

        step_numbers = torch.arange(
            1, self.max_loops + 1, device=device, dtype=dtype
        ).view(1, 1, self.max_loops)
        expected_steps = (step_probs * step_numbers).sum(dim=-1)  # [B, C]

        if mem_losses:
            mem_balance = torch.stack(mem_losses).mean()
        else:
            mem_balance = z0.sum() * 0.0

        eff_targets = (
            target_slots
            if target_slots is not None
            else (slot_overrides[0] if slot_overrides is not None else None)
        )
        if addr_losses:
            mem_addr_loss: Optional[torch.Tensor] = torch.stack(addr_losses).mean()
        elif eff_targets is not None:
            mem_addr_loss = z0.sum() * 0.0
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
        )

    @torch.no_grad()
    def forward_incremental(
        self,
        z0: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> RecurrentOutput:
        """Concept-by-concept incremental execution with true per-(loop, layer) K/V cache.

        Projects each concept's (Q, K, V) once per executed loop step (never re-projecting
        historical prefixes) and reuses precomputed step_mlp modulations across concepts,
        matching adaptive-halting batch forward() within floating-point precision.
        """
        bsz, seq_c, d = z0.shape
        device = z0.device
        dtype = z0.dtype
        if valid_mask is None:
            valid_mask_b = torch.ones(bsz, seq_c, dtype=torch.bool, device=device)
        else:
            valid_mask_b = valid_mask.bool()

        all_step_mods = self._get_step_modulations(device=device, dtype=dtype)
        kv_caches: List[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = [
            [None for _ in range(self.num_core_layers)] for _ in range(self.max_loops)
        ]
        hist_frozen: List[torch.Tensor] = []

        out_latents: List[torch.Tensor] = []
        out_probs: List[torch.Tensor] = []
        out_expected: List[torch.Tensor] = []
        max_exec = 0
        total_active_steps = 0
        total_mem_queries = 0
        all_indices: List[torch.Tensor] = []
        per_step_active = [0 for _ in range(self.max_loops)]

        for c in range(seq_c):
            z0_c = z0[:, c : c + 1, :]  # [B, 1, d]
            valid_c = valid_mask_b[:, c : c + 1]  # [B, 1]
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
                        cur_cache = kv_caches[k][l_idx]
                        cached_len = 0 if cur_cache is None else cur_cache[0].size(2)
                        x_backfill = (
                            torch.cat(hist_frozen[cached_len:c], dim=1)
                            if cached_len < c
                            else None
                        )
                        base = 6 * l_idx
                        layer_mods = tuple(
                            mod_raw[base + offset].view(1, 1, d) for offset in range(6)
                        )
                        upd_c, next_cache = layer.forward_cached_step(
                            cur_c,
                            layer_mods,  # type: ignore[arg-type]
                            kv_cache=cur_cache,
                            x_backfill=x_backfill,
                        )
                        kv_caches[k][l_idx] = next_cache
                        cur_c = torch.where(active_3d, upd_c.to(cur_c.dtype), cur_c)

                    if (
                        self.external_memory is not None
                        and l_idx == self.memory_layer_idx
                        and n_act > 0
                    ):
                        b_idx = active_c.squeeze(1).nonzero(as_tuple=False).squeeze(-1)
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
                            torch.where(halts_now, survival_c, survival_c * hazard_k),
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

            hist_frozen.append(state_c)

            num_done = len(c_step_probs)
            while len(c_step_probs) < self.max_loops:
                c_step_probs.append(torch.zeros(bsz, 1, device=device, dtype=dtype))

            probs_c = torch.stack(c_step_probs, dim=-1)  # [B, 1, K_max]
            states_c = torch.stack(c_step_states, dim=2)  # [B, 1, num_done, d]
            lat_c = (states_c * probs_c[:, :, :num_done].unsqueeze(-1)).sum(dim=2)
            step_nums = torch.arange(
                1, self.max_loops + 1, device=device, dtype=dtype
            ).view(1, 1, self.max_loops)
            exp_c = (probs_c * step_nums).sum(dim=-1)

            out_latents.append(lat_c)
            out_probs.append(probs_c)
            out_expected.append(exp_c)
            if c_indices is not None:
                all_indices.append(c_indices)

        return RecurrentOutput(
            latent_out=torch.cat(out_latents, dim=1) if out_latents else z0,
            step_probs=(
                torch.cat(out_probs, dim=1)
                if out_probs
                else torch.zeros(bsz, 0, self.max_loops, device=device, dtype=dtype)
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
        )
