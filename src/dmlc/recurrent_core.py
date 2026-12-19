"""Pillar B: Weight-Tied Recurrent Depth & Continuous Latent-Space Reasoning Core.

Decouples sequential logical circuit depth from static parameter count via an
input-injected shared-weight Transformer stack modulated by step-conditioned
AdaLN-Zero and governed by a smooth Geometric Hazard adaptive ponder gate.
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
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def ada_rms_norm(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Adaptive RMSNorm modulated by loop-step scale (1 + gamma) and shift beta."""
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rms * (1.0 + gamma) + beta


class CausalConceptSelfAttention(nn.Module):
    """Strictly causal multi-head self-attention over compressed concept sequence."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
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
        x = x + alpha_a * self.attn(h)
        h2 = ada_rms_norm(x, gamma_f, beta_f)
        x = x + alpha_f * self.ffn(h2)
        return x


@dataclass
class RecurrentOutput:
    """Outputs and adaptive compute metrics from LoopedReasoningCore."""

    latent_out: torch.Tensor  # [B, C, d_model] probability-weighted latent output
    step_probs: torch.Tensor  # [B, C, K_max] normalized halting distribution p^(1:K)
    expected_steps: torch.Tensor  # [B, C] continuous expected ponder steps
    executed_steps: int  # actual physical loop iterations executed
    mem_balance_loss: torch.Tensor  # scalar aggregated PKM balance loss
    last_retrieved_indices: Optional[torch.Tensor]  # [B, C, H_m, top_k]


class LoopedReasoningCore(nn.Module):
    """Weight-tied recurrent Transformer core with Geometric Hazard Ponder Gate.

    Iterates directly in continuous d_model latent space for up to max_loops passes
    without projecting intermediate thoughts through a discrete vocabulary softmax.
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
        # Near-zero initialization for AdaLN residual gates stabilizes arbitrary loop depth
        nn.init.zeros_(self.step_mlp[-1].weight)
        nn.init.zeros_(self.step_mlp[-1].bias)
        with torch.no_grad():
            # Initialize alpha gates slightly positive (0.2) so gradients flow on step 0
            bias_view = self.step_mlp[-1].bias.view(6 * num_core_layers + 1, d_model)
            for l_idx in range(num_core_layers):
                bias_view[6 * l_idx + 2].fill_(0.2)  # alpha_attn
                bias_view[6 * l_idx + 5].fill_(0.2)  # alpha_ffn

        # Instantaneous halting hazard head: lambda^(k) = sigmoid(w^T z^(k) + b)
        self.out_norm = RMSNorm(d_model)
        self.halt_head = nn.Linear(d_model, 1)
        init_hazard = min(max(1.0 / max(prior_mean_steps, 1.05), 0.05), 0.95)
        init_bias = math.log(init_hazard / (1.0 - init_hazard))
        nn.init.normal_(self.halt_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.halt_head.bias, init_bias)

    def forward(
        self,
        z0: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        allow_early_exit: Optional[bool] = None,
    ) -> RecurrentOutput:
        """Execute continuous latent rollout across 1..max_loops passes.

        Args:
            z0: [B, C, d_model] initial concept sequence vectors.
            valid_mask: Optional [B, C] boolean mask of valid concepts.
            slot_overrides: Optional dynamic slot table passed to external memory.
            allow_early_exit: If True (default in eval mode), physically terminates the
                loop early once survival S^(k) < halt_eps for all active concepts.
        """
        if allow_early_exit is None:
            allow_early_exit = not self.training

        bsz, seq_c, d = z0.shape
        device = z0.device
        dtype = z0.dtype

        if valid_mask is None:
            valid_mask = torch.ones(bsz, seq_c, dtype=torch.bool, device=device)

        inj_anchor = self.input_inj(z0)
        state = z0

        survival = torch.ones(bsz, seq_c, device=device, dtype=dtype)
        still_running = torch.ones(bsz, seq_c, device=device, dtype=torch.bool)

        step_states: List[torch.Tensor] = []
        step_probs_list: List[torch.Tensor] = []
        mem_losses: List[torch.Tensor] = []
        last_indices: Optional[torch.Tensor] = None
        executed_steps = 0

        for k in range(self.max_loops):
            executed_steps = k + 1
            step_idx = torch.tensor(k, device=device, dtype=torch.long)
            mod_raw = self.step_mlp(self.step_embed(step_idx)).view(
                6 * self.num_core_layers + 1, d
            )
            inj_gate = torch.sigmoid(mod_raw[-1]).view(1, 1, d)

            # Input-anchored state fusion
            cur = state + inj_gate * inj_anchor

            for l_idx, layer in enumerate(self.layers):
                base = 6 * l_idx
                layer_mods = tuple(
                    mod_raw[base + offset].view(1, 1, d) for offset in range(6)
                )
                cur = layer(cur, layer_mods)  # type: ignore[arg-type]

                if (
                    self.external_memory is not None
                    and l_idx == self.memory_layer_idx
                ):
                    mem_out = self.external_memory(
                        cur, valid_mask=valid_mask, slot_overrides=slot_overrides
                    )
                    cur = mem_out.hidden_states
                    mem_losses.append(mem_out.balance_loss)
                    last_indices = mem_out.retrieved_indices

            state = self.out_norm(cur)
            step_states.append(state)

            if k == self.max_loops - 1:
                # Truncated final step absorbs remaining survival mass
                p_k = torch.where(
                    still_running, survival, torch.zeros_like(survival)
                )
                survival = torch.zeros_like(survival)
                still_running = torch.zeros_like(still_running)
                step_probs_list.append(p_k)
            else:
                hazard_k = torch.sigmoid(self.halt_head(state).squeeze(-1))  # [B, C]
                cand_survival = survival * (1.0 - hazard_k)

                if allow_early_exit and k >= 1:
                    halts_now = still_running & (cand_survival < self.halt_eps)
                else:
                    halts_now = torch.zeros_like(still_running)

                p_k = torch.where(
                    ~still_running,
                    torch.zeros_like(survival),
                    torch.where(halts_now, survival, survival * hazard_k),
                )
                survival = torch.where(
                    (~still_running) | halts_now,
                    torch.zeros_like(survival),
                    cand_survival,
                )
                still_running = still_running & (~halts_now)
                step_probs_list.append(p_k)

                if allow_early_exit and not bool((still_running & valid_mask).any()):
                    break

        # Pad unexecuted trailing steps with zeros if early-exited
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
            mem_balance = torch.zeros((), device=device, dtype=dtype)

        return RecurrentOutput(
            latent_out=latent_out,
            step_probs=step_probs,
            expected_steps=expected_steps,
            executed_steps=executed_steps,
            mem_balance_loss=mem_balance,
            last_retrieved_indices=last_indices,
        )
