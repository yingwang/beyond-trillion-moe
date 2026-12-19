"""Pillar A: Ultra-Sparse Differentiable Product-Key External KV Memory.

Offloads static encyclopedic fact storage from dense FFN matrices into an external
key-value slot bank indexed in O(sqrt(N_mem)) via Cartesian product sub-codebooks,
with zero-shot slot hot-swapping and per-batch counterfactual slot overrides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MemoryOutput:
    """Outputs and diagnostics from ProductKeyExternalMemory."""

    hidden_states: torch.Tensor  # [B, C, d_model]
    retrieved_indices: torch.Tensor  # [B, C, H_m, top_k]
    routing_weights: torch.Tensor  # [B, C, H_m, top_k]
    balance_loss: torch.Tensor  # scalar KL-to-uniform sub-key utilization loss


class ProductKeyExternalMemory(nn.Module):
    """Differentiable Product-Key External Memory Bank (N_mem = M^2 slots).

    Sub-key codebooks K^(1), K^(2) of shape [H_m, M, d_q/2] stay in fast HBM,
    while the large value table V of shape [M^2, d_value] can reside in host DRAM
    (simulated via optional CPU pinned-memory offload) and supports zero-gradient
    fact hot-swapping as well as differentiable per-batch counterfactual overrides.
    """

    def __init__(
        self,
        d_model: int,
        d_query: int = 64,
        d_value: int = 256,
        num_heads: int = 2,
        sub_codebook_size: int = 64,
        top_k0: int = 16,
        top_k: int = 8,
        temperature: float = 0.5,
        offload_values_to_cpu: bool = False,
    ) -> None:
        super().__init__()
        if d_query % 2 != 0:
            raise ValueError(f"d_query must be even, got {d_query}")
        if top_k0 > sub_codebook_size:
            raise ValueError("top_k0 cannot exceed sub_codebook_size")
        if top_k > top_k0 * top_k0:
            raise ValueError("top_k cannot exceed top_k0^2")

        self.d_model = d_model
        self.d_query = d_query
        self.d_sub = d_query // 2
        self.d_value = d_value
        self.num_heads = num_heads
        self.sub_size = sub_codebook_size
        self.num_slots = sub_codebook_size * sub_codebook_size
        self.top_k0 = top_k0
        self.top_k = top_k
        self.temperature = temperature
        self.offload_values_to_cpu = offload_values_to_cpu

        # Query projection + strictly per-position subspace normalization
        # (Using elementwise_affine=False LayerNorm avoids cross-sequence causal leakage
        # and small-batch failures while keeping queries on a uniform hypersphere.)
        self.q_proj = nn.Linear(d_model, num_heads * d_query, bias=False)
        self.q_norm_1 = nn.LayerNorm(self.d_sub, elementwise_affine=False)
        self.q_norm_2 = nn.LayerNorm(self.d_sub, elementwise_affine=False)

        # Compact HBM-resident sub-key codebooks: O(sqrt(N_mem)) parameters
        scale = 1.0 / math.sqrt(self.d_sub)
        self.sub_keys_1 = nn.Parameter(
            torch.randn(num_heads, sub_codebook_size, self.d_sub) * scale
        )
        self.sub_keys_2 = nn.Parameter(
            torch.randn(num_heads, sub_codebook_size, self.d_sub) * scale
        )

        # External value bank (N_mem = M^2 slots)
        self.value_bank = nn.Embedding(self.num_slots, d_value)
        nn.init.normal_(self.value_bank.weight, mean=0.0, std=0.02)

        # Gated write-back projection into the reasoning backbone residual stream
        self.out_proj = nn.Linear(d_value, d_model, bias=False)
        self.gate_alpha = nn.Parameter(torch.tensor(0.25))

    @torch.no_grad()
    def hot_swap_slots(
        self, slot_indices: torch.Tensor, new_values: torch.Tensor
    ) -> None:
        """Zero-shot fact update in external memory without touching dense weights."""
        target_device = self.value_bank.weight.device
        idx = slot_indices.to(device=target_device, dtype=torch.long)
        vals = new_values.to(device=target_device, dtype=self.value_bank.weight.dtype)
        self.value_bank.weight.index_copy_(0, idx, vals)

    def _gather_values(
        self,
        global_indices: torch.Tensor,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Fetch external slot values with optional host-DRAM staging and batch overrides.

        Args:
            global_indices: [B, C, H_m, K] integer slot indices in [0, M^2 - 1].
            slot_overrides: Optional tuple (override_idx, override_val) where
                override_idx has shape [B, S_ov] and override_val has shape [B, S_ov, d_value],
                used during counterfactual entity/fact permutation pretraining.
        Returns:
            gathered: [B, C, H_m, K, d_value]
        """
        compute_device = global_indices.device
        if self.offload_values_to_cpu and self.value_bank.weight.device.type == "cpu":
            cpu_idx = global_indices.to("cpu")
            fetched = self.value_bank(cpu_idx).to(compute_device, non_blocking=True)
        else:
            fetched = self.value_bank(global_indices)

        if slot_overrides is not None:
            ov_idx, ov_val = slot_overrides  # [B, S_ov], [B, S_ov, d_v]
            # Match global_indices [B, C, H_m, K, 1] against ov_idx [B, 1, 1, 1, S_ov]
            matches = global_indices.unsqueeze(-1) == ov_idx[:, None, None, None, :]
            any_match = matches.any(dim=-1, keepdim=True)  # [B, C, H_m, K, 1]
            # Weighted pick of first/matching override vector
            match_weights = matches.to(ov_val.dtype)
            match_norm = match_weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
            ov_selected = torch.einsum(
                "bchks,bsd->bchkd", match_weights, ov_val
            ) / match_norm
            fetched = torch.where(any_match, ov_selected, fetched)

        return fetched

    def forward(
        self,
        hidden_states: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> MemoryOutput:
        """Retrieve top-k sparse external facts in O(sqrt(N_mem)) and fuse residually.

        Args:
            hidden_states: [B, C, d_model] concept latent representations.
            valid_mask: Optional [B, C] boolean mask of valid (non-padded) concepts.
            slot_overrides: Optional counterfactual per-batch dynamic slot table.
        """
        bsz, seq_c, _ = hidden_states.shape

        # 1. Project and normalize sub-queries per head: [B, C, H_m, d_sub]
        q = self.q_proj(hidden_states).view(
            bsz, seq_c, self.num_heads, 2, self.d_sub
        )
        q1 = self.q_norm_1(q[:, :, :, 0, :])
        q2 = self.q_norm_2(q[:, :, :, 1, :])

        # 2. Sub-codebook inner products: O(M * d_sub) -> [B, C, H_m, M]
        scores_1 = torch.einsum("bchd,hmd->bchm", q1, self.sub_keys_1)
        scores_2 = torch.einsum("bchd,hmd->bchm", q2, self.sub_keys_2)

        # Sub-key utilization balance loss: KL(marginal_prob || Uniform(M)) >= 0
        p1 = F.softmax(scores_1 / math.sqrt(self.d_sub), dim=-1)
        p2 = F.softmax(scores_2 / math.sqrt(self.d_sub), dim=-1)
        if valid_mask is not None and valid_mask.any():
            mask_f = valid_mask.to(p1.dtype).unsqueeze(-1).unsqueeze(-1)
            denom = mask_f.sum(dim=(0, 1)).clamp_min(1.0)
            mean_p1 = (p1 * mask_f).sum(dim=(0, 1)) / denom  # [H_m, M]
            mean_p2 = (p2 * mask_f).sum(dim=(0, 1)) / denom
        else:
            mean_p1 = p1.mean(dim=(0, 1))
            mean_p2 = p2.mean(dim=(0, 1))

        log_m = math.log(self.sub_size)
        ent_1 = -(mean_p1 * (mean_p1.clamp_min(1e-8)).log()).sum(dim=-1).mean()
        ent_2 = -(mean_p2 * (mean_p2.clamp_min(1e-8)).log()).sum(dim=-1).mean()
        balance_loss = (log_m - 0.5 * (ent_1 + ent_2)).clamp_min(0.0)

        # 3. Two-stage Cartesian Top-k search over k0 x k0 candidate grid
        top_s1, top_i1 = torch.topk(scores_1, k=self.top_k0, dim=-1)  # [B, C, H_m, k0]
        top_s2, top_i2 = torch.topk(scores_2, k=self.top_k0, dim=-1)  # [B, C, H_m, k0]

        # Candidate sum grid: [B, C, H_m, k0, k0] -> flatten to [B, C, H_m, k0^2]
        grid_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).reshape(
            bsz, seq_c, self.num_heads, self.top_k0 * self.top_k0
        )
        grid_indices = (
            top_i1.unsqueeze(-1) * self.sub_size + top_i2.unsqueeze(-2)
        ).reshape(bsz, seq_c, self.num_heads, self.top_k0 * self.top_k0)

        best_scores, best_pos = torch.topk(grid_scores, k=self.top_k, dim=-1)
        global_indices = torch.gather(grid_indices, dim=-1, index=best_pos)

        # 4. Differentiable sparse softmax weighting & external value gather
        scale_temp = max(self.temperature, 1e-3) * math.sqrt(self.d_query)
        routing_weights = F.softmax(best_scores / scale_temp, dim=-1)  # [B, C, H_m, K]

        gathered_vals = self._gather_values(
            global_indices, slot_overrides=slot_overrides
        )  # [B, C, H_m, K, d_value]

        head_readout = torch.einsum(
            "bchk,bchkd->bchd", routing_weights, gathered_vals
        ).mean(dim=2)  # [B, C, d_value]

        out = hidden_states + torch.tanh(self.gate_alpha) * self.out_proj(head_readout)
        return MemoryOutput(
            hidden_states=out,
            retrieved_indices=global_indices,
            routing_weights=routing_weights,
            balance_loss=balance_loss,
        )
