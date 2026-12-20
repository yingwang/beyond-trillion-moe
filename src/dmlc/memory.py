"""Pillar A: Ultra-Sparse Differentiable Product-Key External KV Memory.

Offloads static encyclopedic fact storage from dense FFN matrices into an external
key-value slot bank indexed in O(sqrt(N_mem)) via Cartesian product sub-codebooks,
with zero-shot slot hot-swapping, host-CPU pinned device isolation, row-sparse
value gradients, factorized sub-key addressing supervision, and per-batch
counterfactual slot overrides.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@contextlib.contextmanager
def _guard_no_grad_autocast_cache() -> Iterator[None]:
    """Disable autocast weight caching during no-grad/inference forwards.

    Prevents a no-grad forward pass inside an outer torch.autocast(..., cache_enabled=True)
    scope from populating the thread-local AMP cache with detached low-precision weight casts
    that would otherwise sever parameter gradients on subsequent training forwards.
    """
    if (
        (not torch.is_grad_enabled())
        and torch.is_autocast_cache_enabled()
        and (torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled())
    ):
        torch.set_autocast_cache_enabled(False)
        try:
            yield
        finally:
            torch.set_autocast_cache_enabled(True)
    else:
        yield


def _bump_memory_generation_post_hook(
    module: nn.Module, _incompatible_keys: object
) -> None:
    """Module-level picklable post-hook bumping external memory generation on load."""
    if hasattr(module, "bump_memory_generation"):
        module.bump_memory_generation()


def _cap_rms_last_dim(
    x: torch.Tensor, max_rms: float = 3.0, eps: float = 1e-6
) -> torch.Tensor:
    """Project vectors onto the ball {v : RMS(v) <= max_rms} in float32."""
    x_f = x.float()
    gain = (
        max_rms * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    ).clamp_max(1.0)
    return (x_f * gain).to(x.dtype)


def _soft_rms_normalize_last_dim(
    x: torch.Tensor, min_rms: float = 0.20, eps: float = 1e-6
) -> torch.Tensor:
    """Normalize vectors by max(RMS(x), min_rms) in float32.

    Projects active fact embeddings (RMS >= min_rms) onto unit RMS so no single
    attribute norm dominates across training steps, while avoiding 50x noise
    amplification on near-zero uninitialized background slots (std=0.02).
    """
    x_f = x.float()
    max_gain = 1.0 / max(min_rms, 1e-4)
    gain = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps).clamp_max(max_gain)
    return (x_f * gain).to(x.dtype)


@dataclass
class MemoryOutput:
    """Outputs and diagnostics from ProductKeyExternalMemory."""

    hidden_states: torch.Tensor  # [B, C, d_model]
    retrieved_indices: torch.Tensor  # [B, C, H_m, top_k] natural PKM indices
    routing_weights: torch.Tensor  # [B, C, H_m, top_k] natural routing weights
    balance_loss: torch.Tensor  # scalar KL-to-uniform sub-key utilization loss
    addressing_loss: Optional[torch.Tensor] = None  # factorized sub-key NLL for target slots
    natural_hit_mask: Optional[torch.Tensor] = None  # [B_orig, S_ov] pre-override natural hits
    active_queries: int = 0  # actual valid concept queries executed
    eligible_addressing_queries: int = 0  # causal pre-answer query-target pairs evaluated
    p1_sum: Optional[torch.Tensor] = None  # [H_m, M] float32 sub-key 1 probability sum
    p2_sum: Optional[torch.Tensor] = None  # [H_m, M] float32 sub-key 2 probability sum
    addressing_nll_sum: Optional[torch.Tensor] = None  # scalar float32 sum of per-sample NLLs
    eligible_addressing_samples: int = 0  # count of samples with >=1 eligible addressing query


class EntitySlotRegistry:
    """Independent deterministic entity-to-slot mapping table decoupled from retrieval.

    Assigns each entity ID (or entity token at a designated prompt position) to a
    fixed tuple of external memory slot addresses in [0, num_slots - 1] without
    consulting the model's current retrieved indices.
    """

    def __init__(
        self,
        num_slots: int,
        slots_per_entity: int = 1,
        seed_offset: int = 17,
    ) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        if slots_per_entity <= 0 or slots_per_entity > num_slots:
            raise ValueError(
                f"slots_per_entity must be in [1, {num_slots}], got {slots_per_entity}"
            )
        self.num_slots = num_slots
        self.slots_per_entity = slots_per_entity
        self.seed_offset = seed_offset
        self._explicit_table: Dict[int, Tuple[int, ...]] = {}
        # Choose a stride coprime to num_slots so distinct entity IDs spread across sub-keys
        stride = max(1, int(round(num_slots * 0.61803398875)))
        while math.gcd(stride, num_slots) != 1:
            stride += 1
        self._stride = stride

    def register(self, entity_id: int, slot_ids: Sequence[int]) -> Tuple[int, ...]:
        """Explicitly bind an entity ID to specific external slot indices."""
        if len(slot_ids) != self.slots_per_entity:
            raise ValueError(
                f"Expected {self.slots_per_entity} slots, got {len(slot_ids)}"
            )
        cleaned = tuple(int(s) % self.num_slots for s in slot_ids)
        self._explicit_table[int(entity_id)] = cleaned
        return cleaned

    def slots_for_entity(self, entity_id: int) -> Tuple[int, ...]:
        """Return deterministic slot tuple for a single integer entity ID."""
        eid = int(entity_id)
        if eid in self._explicit_table:
            return self._explicit_table[eid]
        base = ((eid + self.seed_offset) * self._stride) % self.num_slots
        return tuple(
            (base + j * max(1, self._stride // 3 + 1)) % self.num_slots
            for j in range(self.slots_per_entity)
        )

    def lookup(
        self, entity_ids: torch.Tensor, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Map a 1D tensor of [B] entity IDs to [B, slots_per_entity] slot indices."""
        if entity_ids.dim() != 1:
            raise ValueError(
                f"entity_ids must be 1D [B], got shape {tuple(entity_ids.shape)}"
            )
        target_device = device if device is not None else entity_ids.device
        rows: List[Tuple[int, ...]] = [
            self.slots_for_entity(int(e)) for e in entity_ids.detach().cpu().tolist()
        ]
        return torch.tensor(rows, dtype=torch.long, device=target_device)

    def lookup_from_sequences(
        self,
        input_ids: torch.Tensor,
        entity_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract entity tokens at entity_positions (default: pos 0) and map to slots."""
        bsz, seq_t = input_ids.shape
        if seq_t == 0:
            raise ValueError("Cannot extract entity IDs from empty sequence (T=0)")
        if entity_positions is None:
            pos = torch.zeros(bsz, dtype=torch.long, device=input_ids.device)
        else:
            pos = entity_positions.clamp(0, seq_t - 1)
        batch_arange = torch.arange(bsz, device=input_ids.device)
        entity_tokens = input_ids[batch_arange, pos]
        return self.lookup(entity_tokens, device=input_ids.device)


class ProductKeyExternalMemory(nn.Module):
    """Differentiable Product-Key External Memory Bank (N_mem = M^2 slots).

    Sub-key codebooks K^(1), K^(2) of shape [H_m, M, d_q/2] stay in fast HBM,
    while the large value table V of shape [M^2, d_value] can reside permanently in
    host CPU DRAM (offload_values_to_cpu=True, isolated from model.to(device)) with
    optional row-sparse gradients (sparse=True), zero-shot fact hot-swapping, and
    differentiable per-batch counterfactual overrides.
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
        temperature: float = 0.35,
        offload_values_to_cpu: bool = False,
        sparse: bool = False,
        approximate_topk: bool = False,
        augment_override_candidates: bool = True,
    ) -> None:
        super().__init__()
        if d_query < 4 or d_query % 2 != 0:
            raise ValueError(
                f"d_query must be an even integer >= 4 so each subspace has d_sub >= 2 "
                f"for non-degenerate LayerNorm, got {d_query}"
            )
        if top_k0 <= 0 or top_k <= 0:
            raise ValueError(f"top_k0 ({top_k0}) and top_k ({top_k}) must be positive")
        if top_k0 > sub_codebook_size:
            raise ValueError("top_k0 cannot exceed sub_codebook_size")
        if top_k > top_k0 * top_k0:
            raise ValueError("top_k cannot exceed top_k0^2")
        min_exact_k0 = min(top_k, sub_codebook_size)
        if not approximate_topk and top_k0 < min_exact_k0:
            raise ValueError(
                f"Exact Cartesian top-k requires top_k0 >= min(top_k, sub_codebook_size)={min_exact_k0} "
                f"(got top_k0={top_k0}, top_k={top_k}, sub_codebook_size={sub_codebook_size}). "
                "Set approximate_topk=True to allow approximate retrieval."
            )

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
        self.sparse = sparse
        self.approximate_topk = approximate_topk
        self.augment_override_candidates = augment_override_candidates

        # Query projection + strictly per-position subspace normalization
        self.q_proj = nn.Linear(d_model, num_heads * d_query, bias=False)
        self.q_norm_1 = nn.LayerNorm(self.d_sub, elementwise_affine=False)
        self.q_norm_2 = nn.LayerNorm(self.d_sub, elementwise_affine=False)

        # Compact HBM-resident sub-key codebooks: O(sqrt(N_mem)) parameters (unit-RMS init
        # paired with LayerNorm sub-queries so <q, k> / sqrt(d_sub) has unit initial variance)
        self.sub_keys_1 = nn.Parameter(
            torch.randn(num_heads, sub_codebook_size, self.d_sub)
        )
        self.sub_keys_2 = nn.Parameter(
            torch.randn(num_heads, sub_codebook_size, self.d_sub)
        )

        # External value bank (N_mem = M^2 slots); pinned to CPU when offload_values_to_cpu=True
        vb_device = torch.device("cpu") if offload_values_to_cpu else None
        self.value_bank = nn.Embedding(
            self.num_slots, d_value, sparse=sparse, device=vb_device
        )
        if self.value_bank.weight.device.type != "meta":
            nn.init.normal_(self.value_bank.weight, mean=0.0, std=0.02)

        # Gated write-back projection into the reasoning backbone residual stream
        self.out_proj = nn.Linear(d_value, d_model, bias=False)
        self.gate_alpha = nn.Parameter(torch.tensor(0.5))
        self._memory_generation: int = 0
        self.register_load_state_dict_post_hook(_bump_memory_generation_post_hook)

    def bump_memory_generation(self) -> None:
        """Increment explicit memory generation counter for stream cache invalidation."""
        self._memory_generation = int(getattr(self, "_memory_generation", 0)) + 1

    def _validate_slot_indices(self, indices: torch.Tensor, name: str) -> None:
        """Validate that slot indices are integer-typed and strictly in [0, num_slots - 1]."""
        if indices.is_floating_point() or indices.is_complex() or indices.dtype == torch.bool:
            raise TypeError(
                f"{name} must be an integer slot-index tensor, got dtype={indices.dtype}."
            )
        if indices.device.type != "meta" and indices.numel() > 0:
            min_idx = int(indices.min().item())
            max_idx = int(indices.max().item())
            if min_idx < 0 or max_idx >= self.num_slots:
                raise ValueError(
                    f"{name} contains out-of-range slot index in [{min_idx}, {max_idx}]; "
                    f"valid range is [0, {self.num_slots - 1}]."
                )

    def _apply(self, fn, *args, **kwargs):  # type: ignore[no-untyped-def]
        """Keep value_bank resident on host CPU across model.to(device) migrations."""
        self.bump_memory_generation()
        if self.offload_values_to_cpu and "value_bank" in self._modules:
            vb = self._modules.pop("value_bank")
            try:
                ret = super()._apply(fn, *args, **kwargs)
                probe = fn(
                    torch.empty(0, device=vb.weight.device, dtype=vb.weight.dtype)
                )
                if probe.is_floating_point() and probe.dtype != vb.weight.dtype:
                    vb.to(device="cpu", dtype=probe.dtype)
                elif vb.weight.device.type != "cpu":
                    vb.to(device="cpu")
            finally:
                self._modules["value_bank"] = vb
            return ret
        return super()._apply(fn, *args, **kwargs)

    def dense_parameters(self) -> Iterator[nn.Parameter]:
        """Yield all trainable parameters except a row-sparse value_bank weight."""
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if self.sparse and name == "value_bank.weight":
                continue
            yield param

    @torch.no_grad()
    def step_sparse_value_bank(
        self, lr: float, weight_decay: float = 0.0, clear_grad: bool = True
    ) -> int:
        """Apply a row-sparse update touching only retrieved rows of value_bank.weight.

        Avoids allocating any dense [N_mem, d_value] optimizer state or gradient copy.
        Returns the number of unique value-bank rows updated.
        """
        grad = self.value_bank.weight.grad
        if grad is None:
            return 0
        weight = self.value_bank.weight
        if grad.is_sparse:
            coal = grad.coalesce()
            row_idx = coal.indices()[0]
            row_vals = coal.values()
            if row_idx.numel() > 0:
                nz = row_vals.abs().amax(dim=-1) > 0
                row_idx = row_idx[nz]
                row_vals = row_vals[nz]
            if row_idx.numel() > 0:
                if weight_decay != 0.0:
                    cur_rows = weight.index_select(0, row_idx)
                    weight.index_copy_(0, row_idx, cur_rows * (1.0 - lr * weight_decay))
                weight.index_add_(0, row_idx, row_vals, alpha=-lr)
            updated = int(row_idx.numel())
        else:
            nonzero_mask = grad.abs().amax(dim=-1) > 0
            row_idx = nonzero_mask.nonzero(as_tuple=False).squeeze(-1)
            if row_idx.numel() > 0:
                row_vals = grad.index_select(0, row_idx)
                if weight_decay != 0.0:
                    cur_rows = weight.index_select(0, row_idx)
                    weight.index_copy_(0, row_idx, cur_rows * (1.0 - lr * weight_decay))
                weight.index_add_(0, row_idx, row_vals, alpha=-lr)
            updated = int(row_idx.numel())

        if updated > 0:
            self.bump_memory_generation()
        if clear_grad:
            self.value_bank.weight.grad = None
        return updated

    @torch.no_grad()
    def hot_swap_slots(
        self, slot_indices: torch.Tensor, new_values: torch.Tensor
    ) -> None:
        """Zero-shot fact update in external memory without touching dense weights."""
        self._validate_slot_indices(slot_indices, "slot_indices")
        target_device = self.value_bank.weight.device
        idx = slot_indices.reshape(-1).to(device=target_device, dtype=torch.long)
        vals = new_values.reshape(-1, self.d_value).to(
            device=target_device, dtype=self.value_bank.weight.dtype
        )
        if idx.numel() != vals.size(0):
            raise ValueError(
                f"slot_indices count ({idx.numel()}) must match new_values rows ({vals.size(0)})."
            )
        self.value_bank.weight.index_copy_(0, idx, vals)
        self.bump_memory_generation()

    def _gather_values_flat(
        self,
        flat_indices: torch.Tensor,
        batch_row_ids: torch.Tensor,
        dtype: torch.dtype,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Fetch external slot values for [N_valid, H_m, K] active query indices."""
        compute_device = flat_indices.device
        if self.offload_values_to_cpu and self.value_bank.weight.device.type == "cpu":
            cpu_idx = flat_indices.to("cpu")
            fetched = self.value_bank(cpu_idx).to(
                device=compute_device, dtype=dtype, non_blocking=True
            )
        else:
            fetched = self.value_bank(flat_indices).to(dtype=dtype)
        fetched = _soft_rms_normalize_last_dim(fetched)

        if slot_overrides is not None:
            ov_idx, ov_val = slot_overrides  # [B_orig, S_ov], [B_orig, S_ov, d_v]
            q_ov_idx = ov_idx.index_select(0, batch_row_ids)  # [N_valid, S_ov]
            q_ov_val = _soft_rms_normalize_last_dim(
                ov_val.index_select(0, batch_row_ids).to(dtype=dtype)
            )  # [N_valid, S_ov, d_v]

            matches = flat_indices.unsqueeze(-1) == q_ov_idx[:, None, None, :]  # [N, H, K, S_ov]
            any_match = matches.any(dim=-1, keepdim=True)
            match_weights = matches.to(dtype)
            match_norm = match_weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
            ov_selected = torch.einsum("nhks,nsd->nhkd", match_weights, q_ov_val) / match_norm
            fetched = torch.where(any_match, ov_selected, fetched)

        return fetched

    def _compute_factorized_addressing_with_stats(
        self,
        scores_1: torch.Tensor,
        scores_2: torch.Tensor,
        nat_indices: torch.Tensor,
        batch_row_ids: torch.Tensor,
        target_slots: torch.Tensor,
        query_target_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Compute exact O(sqrt(N_mem)) factorized addressing NLL, hit mask, sum, and sample count."""
        self._validate_slot_indices(target_slots, "target_slots")
        num_valid = scores_1.size(0)
        orig_bsz, num_ov = target_slots.shape
        q_targets = target_slots.index_select(0, batch_row_ids)  # [N_valid, S_ov]

        # 1. Unassisted natural pre-override hit detection (strictly masked to eligible queries)
        q_hits = (
            nat_indices.unsqueeze(-1) == q_targets[:, None, None, :]
        ).any(dim=2).any(dim=1)  # [N_valid, S_ov]
        if query_target_mask is not None:
            q_hits = q_hits & query_target_mask
        hit_counts = torch.zeros(
            orig_bsz, num_ov, dtype=torch.long, device=scores_1.device
        )
        hit_counts.index_add_(0, batch_row_ids, q_hits.to(torch.long))
        natural_hit_mask = hit_counts > 0

        # 2. Factorized sub-key log-likelihood: log P1(i1 | q1) + log P2(i2 | q2)
        sub_scale = max(self.temperature, 1e-3) * math.sqrt(self.d_sub)
        log_p1 = F.log_softmax(scores_1 / sub_scale, dim=-1)  # [N_valid, H_m, M]
        log_p2 = F.log_softmax(scores_2 / sub_scale, dim=-1)

        t_i1 = q_targets // self.sub_size
        t_i2 = q_targets % self.sub_size
        idx1 = t_i1.unsqueeze(1).expand(num_valid, self.num_heads, num_ov)
        idx2 = t_i2.unsqueeze(1).expand(num_valid, self.num_heads, num_ov)
        joint_log_p = log_p1.gather(-1, idx1) + log_p2.gather(-1, idx2)  # [N_valid, H_m, S_ov]

        per_batch_nlls: List[torch.Tensor] = []
        for b in range(orig_bsz):
            base_mask_b = batch_row_ids == b
            if not bool(base_mask_b.any()):
                continue
            target_nlls_b: List[torch.Tensor] = []
            for s in range(num_ov):
                mask_bs = (
                    base_mask_b & query_target_mask[:, s]
                    if query_target_mask is not None
                    else base_mask_b
                )
                cnt_bs = int(mask_bs.sum().item())
                if cnt_bs == 0:
                    continue
                lp_bs = joint_log_p[mask_bs, :, s]  # [cnt_bs, H_m]
                mix_nll = (
                    math.log(cnt_bs * self.num_heads)
                    - torch.logsumexp(lp_bs.reshape(-1), dim=0)
                ).clamp_min(0.0)
                if num_ov <= self.num_heads:
                    per_q_nll = (
                        math.log(self.num_heads) - torch.logsumexp(lp_bs, dim=-1)
                    ).clamp_min(0.0)
                    target_nlls_b.append(0.5 * mix_nll + 0.5 * per_q_nll.mean())
                else:
                    target_nlls_b.append(mix_nll)
            if target_nlls_b:
                per_batch_nlls.append(torch.stack(target_nlls_b).mean())

        elig_samples = len(per_batch_nlls)
        if elig_samples > 0:
            addr_nll_sum = torch.stack(per_batch_nlls).sum()
            addr_loss = addr_nll_sum / float(elig_samples)
        else:
            addr_nll_sum = scores_1.sum() * 0.0
            addr_loss = addr_nll_sum
        return addr_loss, natural_hit_mask, addr_nll_sum, elig_samples

    def _compute_factorized_addressing(
        self,
        scores_1: torch.Tensor,
        scores_2: torch.Tensor,
        nat_indices: torch.Tensor,
        batch_row_ids: torch.Tensor,
        target_slots: torch.Tensor,
        query_target_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact O(sqrt(N_mem)) factorized addressing NLL and natural hit mask."""
        addr_loss, natural_hit_mask, _, _ = self._compute_factorized_addressing_with_stats(
            scores_1=scores_1,
            scores_2=scores_2,
            nat_indices=nat_indices,
            batch_row_ids=batch_row_ids,
            target_slots=target_slots,
            query_target_mask=query_target_mask,
        )
        return addr_loss, natural_hit_mask

    def compute_addressing_loss(
        self,
        hidden_states: torch.Tensor,
        target_slots: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        addressing_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Standalone factorized sub-key addressing loss & natural hit mask without value gather."""
        out = self.forward(
            hidden_states,
            valid_mask=valid_mask,
            target_slots=target_slots,
            addressing_mask=addressing_mask,
        )
        assert out.addressing_loss is not None and out.natural_hit_mask is not None
        return out.addressing_loss, out.natural_hit_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        target_slots: Optional[torch.Tensor] = None,
        query_batch_indices: Optional[torch.Tensor] = None,
        include_override_candidates: Optional[bool] = None,
        unpacked_query_layout: Optional[Tuple[int, int, torch.Tensor]] = None,
        addressing_mask: Optional[torch.Tensor] = None,
    ) -> MemoryOutput:
        with _guard_no_grad_autocast_cache():
            return self._forward_impl(
                hidden_states=hidden_states,
                valid_mask=valid_mask,
                slot_overrides=slot_overrides,
                target_slots=target_slots,
                query_batch_indices=query_batch_indices,
                include_override_candidates=include_override_candidates,
                unpacked_query_layout=unpacked_query_layout,
                addressing_mask=addressing_mask,
            )

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        target_slots: Optional[torch.Tensor] = None,
        query_batch_indices: Optional[torch.Tensor] = None,
        include_override_candidates: Optional[bool] = None,
        unpacked_query_layout: Optional[Tuple[int, int, torch.Tensor]] = None,
        addressing_mask: Optional[torch.Tensor] = None,
    ) -> MemoryOutput:
        """Retrieve top-k sparse external facts in O(sqrt(N_mem)) over valid positions only."""
        if target_slots is not None:
            self._validate_slot_indices(target_slots, "target_slots")
        if slot_overrides is not None:
            self._validate_slot_indices(slot_overrides[0], "slot_overrides[0]")

        bsz, seq_c, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        if query_batch_indices is None:
            query_batch_indices = (
                torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, seq_c)
            )

        if valid_mask is None:
            num_valid = bsz * seq_c
            all_valid = True
            valid_idx: Optional[torch.Tensor] = None
        else:
            flat_valid = valid_mask.bool().reshape(-1)
            num_valid = int(flat_valid.sum().item())
            all_valid = num_valid == bsz * seq_c
            valid_idx = (
                None
                if all_valid
                else flat_valid.nonzero(as_tuple=False).squeeze(-1)
            )

        eff_targets = (
            target_slots
            if target_slots is not None
            else (slot_overrides[0] if slot_overrides is not None else None)
        )

        # Strict zero-valid guard: never query or backpropagate through padded concept rows
        if num_valid == 0:
            zero_loss = (
                hidden_states.float().sum() * 0.0
                + self.sub_keys_1.reshape(-1)[0].float() * 0.0
                + self.sub_keys_2.reshape(-1)[0].float() * 0.0
            ).to(dtype)
            empty_idx = torch.zeros(
                bsz, seq_c, self.num_heads, self.top_k, dtype=torch.long, device=device
            )
            empty_w = torch.full(
                (bsz, seq_c, self.num_heads, self.top_k),
                1.0 / self.top_k,
                dtype=dtype,
                device=device,
            )
            hit_mask = (
                torch.zeros_like(eff_targets, dtype=torch.bool)
                if eff_targets is not None
                else None
            )
            return MemoryOutput(
                hidden_states=hidden_states,
                retrieved_indices=empty_idx,
                routing_weights=empty_w,
                balance_loss=zero_loss,
                addressing_loss=zero_loss if eff_targets is not None else None,
                natural_hit_mask=hit_mask,
                active_queries=0,
            )

        flat_h = hidden_states.reshape(bsz * seq_c, self.d_model)
        flat_b = query_batch_indices.reshape(bsz * seq_c)
        if all_valid:
            h_v = flat_h
            b_v = flat_b
        else:
            assert valid_idx is not None
            h_v = flat_h.index_select(0, valid_idx)
            b_v = flat_b.index_select(0, valid_idx)

        # 1. Project and normalize sub-queries & sub-keys in float32 (AMP safe + bounded scale)
        q = self.q_proj(h_v).view(num_valid, self.num_heads, 2, self.d_sub).float()
        q1 = self.q_norm_1(q[:, :, 0, :])
        q2 = self.q_norm_2(q[:, :, 1, :])
        k1 = _cap_rms_last_dim(self.sub_keys_1.float())
        k2 = _cap_rms_last_dim(self.sub_keys_2.float())

        # 2. Sub-codebook inner products: O(M * d_sub) -> [N_valid, H_m, M] float32
        scores_1 = torch.einsum("nhd,hmd->nhm", q1, k1)
        scores_2 = torch.einsum("nhd,hmd->nhm", q2, k2)

        # Sub-key utilization balance loss computed strictly over valid queries
        p1 = F.softmax(scores_1 / math.sqrt(self.d_sub), dim=-1)
        p2 = F.softmax(scores_2 / math.sqrt(self.d_sub), dim=-1)
        p1_sum = p1.sum(dim=0)  # [H_m, M]
        p2_sum = p2.sum(dim=0)
        mean_p1 = p1_sum / float(num_valid)
        mean_p2 = p2_sum / float(num_valid)
        log_m = math.log(self.sub_size)
        ent_1 = -(mean_p1 * (mean_p1.clamp_min(1e-8)).log()).sum(dim=-1).mean()
        ent_2 = -(mean_p2 * (mean_p2.clamp_min(1e-8)).log()).sum(dim=-1).mean()
        balance_loss = (log_m - 0.5 * (ent_1 + ent_2)).clamp_min(0.0)

        # 3. Exact/controlled Two-Stage Cartesian Top-k search over k0 x k0 grid
        top_s1, top_i1 = torch.topk(scores_1, k=self.top_k0, dim=-1)
        top_s2, top_i2 = torch.topk(scores_2, k=self.top_k0, dim=-1)

        grid_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).reshape(
            num_valid, self.num_heads, self.top_k0 * self.top_k0
        )
        grid_indices = (
            top_i1.unsqueeze(-1) * self.sub_size + top_i2.unsqueeze(-2)
        ).reshape(num_valid, self.num_heads, self.top_k0 * self.top_k0)

        best_scores, best_pos = torch.topk(grid_scores, k=self.top_k, dim=-1)
        nat_indices = torch.gather(grid_indices, dim=-1, index=best_pos)  # [N_valid, H_m, K]

        scale_temp = max(self.temperature, 1e-3) * math.sqrt(self.d_query)
        nat_weights_f32 = F.softmax(best_scores / scale_temp, dim=-1)
        nat_weights = nat_weights_f32.to(dtype)

        addressing_loss: Optional[torch.Tensor] = None
        natural_hit_mask: Optional[torch.Tensor] = None
        addressing_nll_sum: Optional[torch.Tensor] = None
        eligible_addr_count = 0
        eligible_addr_samples = 0
        if eff_targets is not None:
            num_ov_t = eff_targets.size(1)
            q_target_mask: Optional[torch.Tensor] = None
            if addressing_mask is not None:
                if addressing_mask.dim() == 2:
                    flat_am = addressing_mask.bool().reshape(bsz * seq_c)
                    am_v = (
                        flat_am
                        if all_valid
                        else flat_am.index_select(0, valid_idx)  # type: ignore[arg-type]
                    )
                    q_target_mask = am_v.unsqueeze(1).expand(num_valid, num_ov_t)
                elif addressing_mask.dim() == 3:
                    flat_am3 = addressing_mask.bool().reshape(bsz * seq_c, num_ov_t)
                    q_target_mask = (
                        flat_am3
                        if all_valid
                        else flat_am3.index_select(0, valid_idx)  # type: ignore[arg-type]
                    )
                else:
                    raise ValueError(
                        f"addressing_mask must be 2D [B, C] or 3D [B, C, S_ov], got {tuple(addressing_mask.shape)}"
                    )
                eligible_addr_count = int(q_target_mask.sum().item())
            else:
                eligible_addr_count = num_valid * num_ov_t

            (
                addressing_loss,
                natural_hit_mask,
                addressing_nll_sum,
                eligible_addr_samples,
            ) = self._compute_factorized_addressing_with_stats(
                scores_1=scores_1,
                scores_2=scores_2,
                nat_indices=nat_indices,
                batch_row_ids=b_v,
                target_slots=eff_targets,
                query_target_mask=q_target_mask,
            )

        # 4. External value gather (with deduplicated candidate union if override training active)
        nat_vals = self._gather_values_flat(
            nat_indices, b_v, dtype=torch.float32, slot_overrides=slot_overrides
        )
        do_augment = (
            self.augment_override_candidates
            if include_override_candidates is None
            else include_override_candidates
        )
        if slot_overrides is not None and do_augment:
            ov_idx, ov_val = slot_overrides
            q_ov_idx = ov_idx.index_select(0, b_v)  # [N_valid, S_ov]
            num_ov = q_ov_idx.size(1)
            ov_i1 = (
                (q_ov_idx // self.sub_size)
                .clamp(0, self.sub_size - 1)
                .unsqueeze(1)
                .expand(num_valid, self.num_heads, num_ov)
            )
            ov_i2 = (
                (q_ov_idx % self.sub_size)
                .clamp(0, self.sub_size - 1)
                .unsqueeze(1)
                .expand(num_valid, self.num_heads, num_ov)
            )
            ov_scores = scores_1.gather(-1, ov_i1) + scores_2.gather(-1, ov_i2)
            already_in_nat = (
                q_ov_idx.unsqueeze(1).unsqueeze(2) == nat_indices.unsqueeze(-1)
            ).any(dim=2)
            if num_ov > 1:
                dup_in_ov = (
                    (q_ov_idx.unsqueeze(2) == q_ov_idx.unsqueeze(1))
                    .tril(diagonal=-1)
                    .any(dim=2)
                    .unsqueeze(1)
                    .expand_as(already_in_nat)
                )
                mask_out = already_in_nat | dup_in_ov
            else:
                mask_out = already_in_nat

            masked_ov_scores = ov_scores.masked_fill(mask_out, float("-inf"))
            all_scores = torch.cat([best_scores, masked_ov_scores], dim=-1)
            all_weights = F.softmax(all_scores / scale_temp, dim=-1)
            q_ov_vals = (
                _soft_rms_normalize_last_dim(ov_val.index_select(0, b_v).float())
                .unsqueeze(1)
                .expand(num_valid, self.num_heads, num_ov, self.d_value)
            )
            all_vals = torch.cat([nat_vals, q_ov_vals], dim=2)
            head_readout = torch.einsum(
                "nhk,nhkd->nhd", all_weights, all_vals
            ).mean(dim=1)
        else:
            head_readout = torch.einsum(
                "nhk,nhkd->nhd", nat_weights_f32, nat_vals
            ).mean(dim=1)

        proj_out = self.out_proj(head_readout.to(dtype))
        delta_v = (
            torch.tanh(self.gate_alpha).to(proj_out.dtype) * proj_out
        ).to(dtype)

        if all_valid:
            out = (h_v + delta_v).view(bsz, seq_c, self.d_model)
            full_indices = nat_indices.view(bsz, seq_c, self.num_heads, self.top_k)
            full_weights = nat_weights.view(bsz, seq_c, self.num_heads, self.top_k)
        else:
            assert valid_idx is not None
            out_flat = flat_h.clone()
            out_flat.index_add_(0, valid_idx, delta_v)
            out = out_flat.view(bsz, seq_c, self.d_model)

            full_indices_flat = torch.zeros(
                bsz * seq_c,
                self.num_heads,
                self.top_k,
                dtype=torch.long,
                device=device,
            )
            full_indices_flat.index_copy_(0, valid_idx, nat_indices)
            full_indices = full_indices_flat.view(
                bsz, seq_c, self.num_heads, self.top_k
            )

            full_weights_flat = torch.full(
                (bsz * seq_c, self.num_heads, self.top_k),
                1.0 / self.top_k,
                dtype=dtype,
                device=device,
            )
            full_weights_flat.index_copy_(0, valid_idx, nat_weights)
            full_weights = full_weights_flat.view(
                bsz, seq_c, self.num_heads, self.top_k
            )

        if unpacked_query_layout is not None:
            orig_bsz, orig_seq_c, orig_flat_pos = unpacked_query_layout
            active_flat_pos = (
                orig_flat_pos if all_valid else orig_flat_pos.index_select(0, valid_idx)  # type: ignore[arg-type]
            )
            unpacked_indices = torch.full(
                (orig_bsz * orig_seq_c, self.num_heads, self.top_k),
                -1,
                dtype=torch.long,
                device=device,
            )
            unpacked_indices.index_copy_(0, active_flat_pos, nat_indices)
            full_indices = unpacked_indices.view(
                orig_bsz, orig_seq_c, self.num_heads, self.top_k
            )

            unpacked_weights = torch.zeros(
                orig_bsz * orig_seq_c,
                self.num_heads,
                self.top_k,
                dtype=dtype,
                device=device,
            )
            unpacked_weights.index_copy_(0, active_flat_pos, nat_weights)
            full_weights = unpacked_weights.view(
                orig_bsz, orig_seq_c, self.num_heads, self.top_k
            )

        return MemoryOutput(
            hidden_states=out,
            retrieved_indices=full_indices,
            routing_weights=full_weights,
            balance_loss=balance_loss,
            addressing_loss=addressing_loss,
            natural_hit_mask=natural_hit_mask,
            active_queries=num_valid,
            eligible_addressing_queries=eligible_addr_count,
            p1_sum=p1_sum,
            p2_sum=p2_sum,
            addressing_nll_sum=addressing_nll_sum,
            eligible_addressing_samples=eligible_addr_samples,
        )
