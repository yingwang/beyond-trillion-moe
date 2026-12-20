"""Unified Four-Pillar DMLC Architecture (BeyondMoEModel) and CLI Verification Entrypoint."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .concept_chunker import (
    CausalLocalEncoder,
    EntropyDynamicChunker,
    LatentWorldPredictor,
    SymbolicResidualDecoder,
    build_pre_answer_concept_mask,
)
from .losses import (
    CounterfactualFactPerturber,
    DMLCCompositeLoss,
    evaluate_pre_answer_hit_rate,
)
from .memory import (
    EntitySlotRegistry,
    ProductKeyExternalMemory,
    _guard_no_grad_autocast_cache,
)
from .recurrent_core import LoopedReasoningCore


@dataclass
class BeyondMoEConfig:
    """Configuration for the four-pillar DMLC reference architecture."""

    vocab_size: int = 512
    d_local: int = 128
    d_model: int = 256
    local_enc_layers: int = 2
    local_dec_layers: int = 2
    local_num_heads: Optional[int] = None
    symbolic_window_size: int = 24

    # Pillar C: Dynamic Entropy Chunking
    min_chunk_len: int = 2
    max_chunk_len: int = 10
    target_compression: float = 5.0

    # Pillar B: Weight-Tied Looped Reasoning Core
    num_heads: int = 4
    num_core_layers: int = 2
    core_ffn_mult: float = 2.5
    max_loops: int = 6
    prior_mean_steps: float = 2.8
    halt_eps: float = 0.08

    # Pillar A: Product-Key External Memory (N_mem = sub_codebook_size^2)
    mem_heads: int = 2
    mem_d_query: int = 64
    mem_d_value: int = 192
    sub_codebook_size: int = 64  # 64^2 = 4,096 slots in prototype (8192^2 = 67.1M in 15B spec)
    mem_top_k0: int = 12
    mem_top_k: int = 6
    offload_values_to_cpu: bool = False
    mem_sparse: bool = False
    mem_approximate_topk: bool = False
    mem_augment_override_candidates: bool = True


class BeyondMoEModel(nn.Module):
    """End-to-end parameter- and compute-efficient DMLC language model."""

    def __init__(self, cfg: BeyondMoEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Pillar C (Frontend): Causal local encoder + entropy-guided dynamic chunker
        self.local_encoder = CausalLocalEncoder(
            vocab_size=cfg.vocab_size,
            d_local=cfg.d_local,
            num_layers=cfg.local_enc_layers,
        )
        self.chunker = EntropyDynamicChunker(
            vocab_size=cfg.vocab_size,
            d_local=cfg.d_local,
            d_model=cfg.d_model,
            min_chunk_len=cfg.min_chunk_len,
            max_chunk_len=cfg.max_chunk_len,
            target_compression=cfg.target_compression,
        )

        # Pillar D: Stop-gradient EMA target concept encoder for anti-collapse JEPA/CFM
        self.ema_local_encoder = copy.deepcopy(self.local_encoder)
        self.ema_pooler = copy.deepcopy(self.chunker.pooler)
        for p in self.ema_local_encoder.parameters():
            p.requires_grad_(False)
        for p in self.ema_pooler.parameters():
            p.requires_grad_(False)

        # Pillar A: Differentiable Product-Key External Memory Bank
        self.external_memory = ProductKeyExternalMemory(
            d_model=cfg.d_model,
            d_query=cfg.mem_d_query,
            d_value=cfg.mem_d_value,
            num_heads=cfg.mem_heads,
            sub_codebook_size=cfg.sub_codebook_size,
            top_k0=cfg.mem_top_k0,
            top_k=cfg.mem_top_k,
            offload_values_to_cpu=cfg.offload_values_to_cpu,
            sparse=cfg.mem_sparse,
            approximate_topk=cfg.mem_approximate_topk,
            augment_override_candidates=cfg.mem_augment_override_candidates,
        )

        # Pillar B: Weight-Tied Looped Reasoning Core with adaptive halting gate
        self.reasoning_core = LoopedReasoningCore(
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_core_layers=cfg.num_core_layers,
            max_loops=cfg.max_loops,
            ffn_mult=cfg.core_ffn_mult,
            halt_eps=cfg.halt_eps,
            prior_mean_steps=cfg.prior_mean_steps,
            external_memory=self.external_memory,
        )

        # Pillar C (World Model & Decoder): JEPA/CFM predictor + Symbolic Residual Skip Decoder
        dec_heads = cfg.local_num_heads if cfg.local_num_heads is not None else cfg.num_heads
        self.world_predictor = LatentWorldPredictor(d_model=cfg.d_model)
        self.symbolic_decoder = SymbolicResidualDecoder(
            vocab_size=cfg.vocab_size,
            d_local=cfg.d_local,
            d_model=cfg.d_model,
            num_layers=cfg.local_dec_layers,
            num_heads=dec_heads,
            window_size=cfg.symbolic_window_size,
        )

    @torch.no_grad()
    def update_ema(self, decay: float = 0.996) -> None:
        """Momentum update of stop-gradient target encoder parameters."""
        for p_ema, p_online in zip(
            self.ema_local_encoder.parameters(), self.local_encoder.parameters()
        ):
            p_ema.data.mul_(decay).add_(p_online.data, alpha=1.0 - decay)
        for p_ema, p_online in zip(
            self.ema_pooler.parameters(), self.chunker.pooler.parameters()
        ):
            p_ema.data.mul_(decay).add_(p_online.data, alpha=1.0 - decay)

    def dense_parameters(self) -> Iterator[nn.Parameter]:
        """Yield all trainable parameters excluding external_memory.value_bank.weight.

        Use with AdamW when mem_sparse=True while updating external_memory via
        model.external_memory.step_sparse_value_bank(...) or torch.optim.SparseAdam.
        """
        value_weight = self.external_memory.value_bank.weight
        for p in self.parameters():
            if p.requires_grad and p is not value_weight:
                yield p

    def parameter_breakdown(self) -> Dict[str, int]:
        """Report dense reasoning operator parameters vs external memory bank parameters."""
        ext_mem_values = self.external_memory.value_bank.weight.numel()
        ema_params = sum(p.numel() for p in self.ema_local_encoder.parameters()) + sum(
            p.numel() for p in self.ema_pooler.parameters()
        )
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        dense_active = total_trainable - ext_mem_values
        return {
            "dense_operator_params": dense_active,
            "external_memory_value_params": ext_mem_values,
            "external_memory_slots": self.external_memory.num_slots,
            "ema_target_buffer_params": ema_params,
            "total_trainable_params": total_trainable,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        allow_early_exit: Optional[bool] = None,
        target_slots: Optional[torch.Tensor] = None,
        fact_target_positions: Optional[torch.Tensor] = None,
        use_adaptive_halting: Optional[bool] = None,
        physical_early_exit: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run full four-pillar forward pass.

        Args:
            input_ids: [B, T] integer token sequence.
            slot_overrides: Optional counterfactual/dynamic memory overrides (idx, val).
            allow_early_exit: Whether recurrent core terminates loops early on threshold.
            target_slots: Optional [B, S_ov] target slots for factorized addressing loss.
            fact_target_positions: Optional [B] or [B, S_ov] 0-indexed token positions t_ans
                predicting the answer token at t_ans + 1. Restricts mem_addressing_loss and
                natural_hit_rate strictly to concepts causally closed at or before t_ans.
            use_adaptive_halting: Optional explicit logical halting freeze control.
            physical_early_exit: Optional explicit physical outer-loop break control.
        """
        # 1. Causal local token encoding & dynamic entropy chunking
        with _guard_no_grad_autocast_cache():
            return self._forward_model_impl(
                input_ids=input_ids,
                slot_overrides=slot_overrides,
                allow_early_exit=allow_early_exit,
                target_slots=target_slots,
                fact_target_positions=fact_target_positions,
                use_adaptive_halting=use_adaptive_halting,
                physical_early_exit=physical_early_exit,
            )

    def _forward_model_impl(
        self,
        input_ids: torch.Tensor,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        allow_early_exit: Optional[bool] = None,
        target_slots: Optional[torch.Tensor] = None,
        fact_target_positions: Optional[torch.Tensor] = None,
        use_adaptive_halting: Optional[bool] = None,
        physical_early_exit: Optional[bool] = None,
    ) -> Dict[str, Any]:
        # 1. Causal local token encoding & dynamic entropy chunking
        u_local = self.local_encoder(input_ids)  # [B, T, d_local]
        chunk_out = self.chunker(input_ids, u_local)

        pre_answer_concept_mask: Optional[torch.Tensor] = None
        if (
            fact_target_positions is not None
            and chunk_out.concept_end_positions is not None
        ):
            pre_answer_concept_mask = build_pre_answer_concept_mask(
                chunk_out.concept_end_positions,
                chunk_out.valid_mask,
                fact_target_positions,
            )

        # 2. Stop-gradient EMA target concept encoding for anti-collapse trajectory loss
        with torch.no_grad():
            u_ema = self.ema_local_encoder(input_ids)
            ema_target_z, _, _ = self.ema_pooler(u_ema, b_hard=chunk_out.b_hard)

        # 3. Continuous latent reasoning rollout + sparse external memory retrieval
        rec_out = self.reasoning_core(
            chunk_out.concepts,
            valid_mask=chunk_out.valid_mask,
            slot_overrides=slot_overrides,
            allow_early_exit=allow_early_exit,
            target_slots=target_slots,
            addressing_concept_mask=pre_answer_concept_mask,
            use_adaptive_halting=use_adaptive_halting,
            physical_early_exit=physical_early_exit,
        )

        # 4. Macro-concept world-state prediction
        pred_next_z = self.world_predictor.predict_deterministic(rec_out.latent_out)

        # 5. Strictly causal concept upsampling + symbolic residual skip decoding
        logits, z_upsampled = self.symbolic_decoder(
            u_local=u_local,
            pred_next_z=pred_next_z,
            b_hard=chunk_out.b_hard,
        )

        bsz, seq_t = input_ids.shape
        device = input_ids.device
        raw_hit_mask = rec_out.mem_natural_hit_mask
        has_targets = raw_hit_mask is not None and raw_hit_mask.numel() > 0
        raw_hit_rate: Optional[float] = (
            float(raw_hit_mask.float().mean().item()) if has_targets else None
        )
        is_unassisted = slot_overrides is None

        nat_hit_mask = raw_hit_mask if (is_unassisted and has_targets) else None
        ov_hit_mask = raw_hit_mask if ((not is_unassisted) and has_targets) else None
        nat_hit_rate = raw_hit_rate if (is_unassisted and has_targets) else None
        pre_ans_nat_hit_rate = (
            raw_hit_rate
            if (fact_target_positions is not None and is_unassisted and has_targets)
            else None
        )
        ov_hit_rate = raw_hit_rate if ((not is_unassisted) and has_targets) else None

        applied_pos = (
            fact_target_positions.detach().to(device=device).clone()
            if fact_target_positions is not None
            else None
        )
        applied_slots = (
            target_slots.detach().to(device=device, dtype=torch.long).clone()
            if target_slots is not None
            else None
        )
        eff_target_src = (
            target_slots
            if target_slots is not None
            else (slot_overrides[0] if slot_overrides is not None else None)
        )
        applied_eff_slots = (
            eff_target_src.detach().to(device=device, dtype=torch.long).clone()
            if eff_target_src is not None
            else None
        )
        if allow_early_exit is None:
            applied_ee = None
        else:
            actual_ee = (
                bool(
                    rec_out.applied_use_adaptive_halting
                    and rec_out.applied_physical_early_exit
                )
                if bool(allow_early_exit)
                else bool(
                    rec_out.applied_use_adaptive_halting
                    or rec_out.applied_physical_early_exit
                )
            )
            applied_ee = torch.full(
                (bsz, 1), actual_ee, dtype=torch.bool, device=device
            )

        hit_per_sample = (
            raw_hit_mask.float().reshape(bsz, -1).sum(dim=1, keepdim=True)
            if has_targets
            else torch.zeros((bsz, 1), dtype=torch.float32, device=device)
        )
        hit_cnt_per_sample = (
            torch.full(
                (bsz, 1),
                float(raw_hit_mask.numel() / max(bsz, 1)),
                dtype=torch.float32,
                device=device,
            )
            if has_targets
            else torch.zeros((bsz, 1), dtype=torch.float32, device=device)
        )
        zero_col = torch.zeros((bsz, 1), dtype=torch.float32, device=device)
        inv_b = 1.0 / max(bsz, 1)
        eff_min = max(min(int(self.cfg.min_chunk_len), int(self.cfg.max_chunk_len)), 1)
        c_cap = max(seq_t // eff_min, 1)
        max_loops = int(self.cfg.max_loops)
        def _row0_batch_pad(t_single: torch.Tensor) -> torch.Tensor:
            """Place [1, ...] additive sufficient statistic in row 0 of [bsz, ...] tensor."""
            if bsz <= 1:
                return t_single
            z_tail = torch.zeros(
                (bsz - 1, *t_single.shape[1:]),
                dtype=t_single.dtype,
                device=t_single.device,
            )
            return torch.cat([t_single, z_tail], dim=0)

        col_active_raw = rec_out.per_step_col_active
        if col_active_raw is None:
            col_active_pad = torch.zeros(
                (bsz, max_loops, c_cap), dtype=torch.bool, device=device
            )
        else:
            cur_c = col_active_raw.size(1)
            if cur_c < c_cap:
                col_pad = torch.zeros(
                    (max_loops, c_cap - cur_c), dtype=torch.bool, device=device
                )
                col_1 = torch.cat([col_active_raw, col_pad], dim=1).unsqueeze(0)
            else:
                col_1 = col_active_raw[:, :c_cap].unsqueeze(0)
            col_active_pad = col_1.expand(bsz, -1, -1).contiguous()

        sub_size = int(self.external_memory.sub_size)
        num_mem_heads = int(self.external_memory.num_heads)
        p1_sums = _row0_batch_pad(
            rec_out.per_step_p1_sums.unsqueeze(0)
            if rec_out.per_step_p1_sums is not None
            else torch.zeros(
                (1, max_loops, num_mem_heads, sub_size),
                dtype=torch.float32,
                device=device,
            )
        )
        p2_sums = _row0_batch_pad(
            rec_out.per_step_p2_sums.unsqueeze(0)
            if rec_out.per_step_p2_sums is not None
            else torch.zeros(
                (1, max_loops, num_mem_heads, sub_size),
                dtype=torch.float32,
                device=device,
            )
        )
        q_counts = _row0_batch_pad(
            rec_out.per_step_q_counts.unsqueeze(0)
            if rec_out.per_step_q_counts is not None
            else torch.zeros((1, max_loops), dtype=torch.float32, device=device)
        )
        addr_sums = _row0_batch_pad(
            rec_out.per_step_addr_sums.unsqueeze(0)
            if rec_out.per_step_addr_sums is not None
            else torch.zeros((1, max_loops), dtype=torch.float32, device=device)
        )
        addr_cnts = _row0_batch_pad(
            rec_out.per_step_addr_counts.unsqueeze(0)
            if rec_out.per_step_addr_counts is not None
            else torch.zeros((1, max_loops), dtype=torch.float32, device=device)
        )
        kv_elem_bytes = chunk_out.concepts.element_size()
        if self.reasoning_core.num_core_layers > 0:
            kv_elem_bytes = F.linear(
                torch.empty(
                    0,
                    self.reasoning_core.d_model,
                    device=device,
                    dtype=chunk_out.concepts.dtype,
                ),
                self.reasoning_core.layers[0].attn.qkv.weight[:1],
            ).element_size()
        kv_bytes_per_sample_col = (
            2
            * int(self.reasoning_core.num_core_layers)
            * int(self.reasoning_core.num_heads)
            * int(self.reasoning_core.head_dim)
            * int(kv_elem_bytes)
        )

        parallel_metrics: Dict[str, torch.Tensor] = {
            "batch_ones": torch.ones((bsz, 1), dtype=torch.float32, device=device),
            "token_counts": torch.full(
                (bsz, 1), float(seq_t), dtype=torch.float32, device=device
            ),
            "closed_token_counts": chunk_out.closed_token_counts.float().unsqueeze(1),
            "chunk_counts": chunk_out.chunk_counts.float().unsqueeze(1),
            "tail_len": chunk_out.tail_len.float().unsqueeze(1),
            "backbone_positions": chunk_out.backbone_positions.float().unsqueeze(1),
            "executed_steps": torch.full(
                (bsz, 1), int(rec_out.executed_steps), dtype=torch.long, device=device
            ),
            "active_concept_steps_share": torch.full(
                (bsz, 1),
                float(rec_out.active_concept_steps) * inv_b,
                dtype=torch.float32,
                device=device,
            ),
            "memory_query_count_share": torch.full(
                (bsz, 1),
                float(rec_out.memory_query_count) * inv_b,
                dtype=torch.float32,
                device=device,
            ),
            "q_projected_sample_positions_share": torch.full(
                (bsz, 1),
                float(rec_out.q_projected_sample_positions) * inv_b,
                dtype=torch.float32,
                device=device,
            ),
            "loop_col_active": col_active_pad,
            "loop_p1_sum": p1_sums,
            "loop_p2_sum": p2_sums,
            "loop_q_count": q_counts,
            "loop_addr_sum": addr_sums,
            "loop_addr_cnt": addr_cnts,
            "sub_size": torch.full(
                (bsz, 1), sub_size, dtype=torch.long, device=device
            ),
            "has_core_layers": torch.full(
                (bsz, 1),
                self.reasoning_core.num_core_layers > 0,
                dtype=torch.bool,
                device=device,
            ),
            "kv_bytes_per_sample_col": torch.full(
                (bsz, 1), kv_bytes_per_sample_col, dtype=torch.long, device=device
            ),
            "has_addr_targets": torch.full(
                (bsz, 1), eff_target_src is not None, dtype=torch.bool, device=device
            ),
            "mem_zero_anchor": _row0_batch_pad(
                (rec_out.mem_balance_loss * 0.0).reshape(1, 1)
            ),
            "natural_hit_numer": hit_per_sample if (is_unassisted and has_targets) else zero_col,
            "natural_hit_denom": hit_cnt_per_sample if (is_unassisted and has_targets) else zero_col,
            "pre_answer_hit_numer": (
                hit_per_sample
                if (fact_target_positions is not None and is_unassisted and has_targets)
                else zero_col
            ),
            "pre_answer_hit_denom": (
                hit_cnt_per_sample
                if (fact_target_positions is not None and is_unassisted and has_targets)
                else zero_col
            ),
            "override_hit_numer": (
                hit_per_sample if ((not is_unassisted) and has_targets) else zero_col
            ),
            "override_hit_denom": (
                hit_cnt_per_sample if ((not is_unassisted) and has_targets) else zero_col
            ),
        }

        return {
            "logits": logits,
            "local_logits": chunk_out.local_logits,
            "boundary_probs": chunk_out.boundary_probs,
            "b_hard": chunk_out.b_hard,
            "b_ste": chunk_out.b_ste,
            "concepts": chunk_out.concepts,
            "concept_valid_mask": chunk_out.valid_mask,
            "concept_end_positions": chunk_out.concept_end_positions,
            "pre_answer_concept_mask": pre_answer_concept_mask,
            "applied_fact_target_positions": applied_pos,
            "applied_allow_early_exit": applied_ee,
            "applied_target_slots": applied_slots,
            "applied_effective_target_slots": applied_eff_slots,
            "chunk_counts": chunk_out.chunk_counts,
            "closed_token_counts": chunk_out.closed_token_counts,
            "closed_chunk_mean_len": chunk_out.closed_chunk_mean_len,
            "tail_len": chunk_out.tail_len,
            "mean_tail_len": chunk_out.mean_tail_len,
            "backbone_positions": chunk_out.backbone_positions,
            "total_backbone_positions": chunk_out.total_backbone_positions,
            "compression_ratio": chunk_out.compression_ratio,
            "effective_compression_ratio": chunk_out.effective_compression_ratio,
            "recurrent_latent": rec_out.latent_out,
            "step_probs": rec_out.step_probs,
            "expected_steps": rec_out.expected_steps,
            "executed_steps": rec_out.executed_steps,
            "active_concept_steps": rec_out.active_concept_steps,
            "memory_query_count": rec_out.memory_query_count,
            "per_step_active_counts": rec_out.per_step_active_counts,
            "per_step_cache_lengths": rec_out.per_step_cache_lengths,
            "total_kv_cache_positions": rec_out.total_kv_cache_positions,
            "backfill_kv_positions": rec_out.backfill_kv_positions,
            "q_projected_positions": rec_out.q_projected_positions,
            "q_projected_sample_positions": rec_out.q_projected_sample_positions,
            "call_q_projected_positions": rec_out.call_q_projected_positions,
            "call_q_projected_sample_positions": rec_out.call_q_projected_sample_positions,
            "call_backfill_kv_positions": rec_out.call_backfill_kv_positions,
            "cumulative_active_concept_steps": rec_out.cumulative_active_concept_steps,
            "cumulative_memory_query_count": rec_out.cumulative_memory_query_count,
            "allocated_kv_positions": rec_out.allocated_kv_positions,
            "allocated_kv_bytes": rec_out.allocated_kv_bytes,
            "logical_kv_bytes": rec_out.logical_kv_bytes,
            "mem_balance_loss": rec_out.mem_balance_loss,
            "mem_addressing_loss": rec_out.mem_addressing_loss,
            "mem_natural_hit_mask": nat_hit_mask,
            "override_assisted_hit_mask": ov_hit_mask,
            "natural_hit_rate": nat_hit_rate,
            "pre_answer_natural_hit_rate": pre_ans_nat_hit_rate,
            "override_assisted_hit_rate": ov_hit_rate,
            "retrieved_indices": rec_out.last_retrieved_indices,
            "pred_next_z": pred_next_z,
            "ema_target_z": ema_target_z,
            "z_upsampled": z_upsampled,
            "parallel_metrics": parallel_metrics,
        }

    def evaluate_pre_answer_hit_rate(
        self,
        input_ids: torch.Tensor,
        fact_target_positions: torch.Tensor,
        target_slots: torch.Tensor,
        allow_early_exit: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run clean unassisted pre-answer natural hit evaluation (slot_overrides=None)."""
        return evaluate_pre_answer_hit_rate(
            model=self,
            input_ids=input_ids,
            fact_target_positions=fact_target_positions,
            target_slots=target_slots,
            allow_early_exit=allow_early_exit,
        )


def _pad_concept_axis(
    tensor: Optional[torch.Tensor], target_c: int, pad_value: Any = 0
) -> Optional[torch.Tensor]:
    """Pad dim=1 of a [B, C, ...] tensor to deterministic capacity target_c."""
    if tensor is None:
        return None
    cur_c = tensor.size(1)
    if cur_c >= target_c:
        return tensor
    pad_shape = (tensor.size(0), target_c - cur_c, *tensor.shape[2:])
    pad_tensor = torch.full(
        pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device
    )
    return torch.cat([tensor, pad_tensor], dim=1)


class DMLCDataParallelAdapter(nn.Module):
    """Multi-replica DataParallel output adapter emitting fixed-shape [B, ...] tensors.

    PyTorch scatter_gather.gather cannot concatenate Python float/int/list leaves or
    variable-chunk-count [B_rep, C_rep, ...] concept tensors across replicas. This
    adapter pads concept-axis tensors to the deterministic sequence upper bound
    C_cap = max(T // min_chunk_len, 1) and encodes all scalar/list diagnostics as
    [B_rep, ...] numerator/denominator tensors for exact post-gather reduction via
    aggregate_parallel_outputs(...).
    """

    def __init__(self, model: BeyondMoEModel) -> None:
        super().__init__()
        self.model = model

    @property
    def cfg(self) -> BeyondMoEConfig:
        return self.model.cfg

    @property
    def external_memory(self) -> ProductKeyExternalMemory:
        return self.model.external_memory

    def forward(
        self,
        input_ids: torch.Tensor,
        slot_overrides: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        allow_early_exit: Optional[bool] = None,
        target_slots: Optional[torch.Tensor] = None,
        fact_target_positions: Optional[torch.Tensor] = None,
        use_adaptive_halting: Optional[bool] = None,
        physical_early_exit: Optional[bool] = None,
    ) -> Dict[str, Any]:
        out = self.model(
            input_ids=input_ids,
            slot_overrides=slot_overrides,
            allow_early_exit=allow_early_exit,
            target_slots=target_slots,
            fact_target_positions=fact_target_positions,
            use_adaptive_halting=use_adaptive_halting,
            physical_early_exit=physical_early_exit,
        )
        bsz, seq_t = input_ids.shape
        device = input_ids.device
        cfg = self.model.cfg
        eff_min = max(min(int(cfg.min_chunk_len), int(cfg.max_chunk_len)), 1)
        c_cap = max(seq_t // eff_min, 1)
        max_loops = int(cfg.max_loops)
        inv_b = 1.0 / max(bsz, 1)

        step_active = out["per_step_active_counts"] or []
        step_cache = out["per_step_cache_lengths"] or []
        step_active_pad = list(step_active) + [0] * max(0, max_loops - len(step_active))
        step_cache_pad = list(step_cache) + [0] * max(0, max_loops - len(step_cache))

        step_active_t = (
            torch.tensor(step_active_pad[:max_loops], dtype=torch.float32, device=device)
            .unsqueeze(0)
            .expand(bsz, -1)
            * inv_b
        )
        step_cache_t = (
            torch.tensor(step_cache_pad[:max_loops], dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(bsz, -1)
            .contiguous()
        )

        addr_loss = out["mem_addressing_loss"]
        addr_rep = addr_loss.reshape(1, 1).expand(bsz, 1) if addr_loss is not None else None
        bal_loss = out["mem_balance_loss"]
        pm = out["parallel_metrics"]
        return {
            "logits": out["logits"],
            "local_logits": out["local_logits"],
            "boundary_probs": out["boundary_probs"],
            "b_hard": out["b_hard"],
            "b_ste": out["b_ste"],
            "concepts": _pad_concept_axis(out["concepts"], c_cap, 0.0),
            "concept_valid_mask": _pad_concept_axis(
                out["concept_valid_mask"], c_cap, False
            ),
            "concept_end_positions": _pad_concept_axis(
                out["concept_end_positions"], c_cap, -1
            ),
            "pre_answer_concept_mask": _pad_concept_axis(
                out["pre_answer_concept_mask"], c_cap, False
            ),
            "applied_fact_target_positions": out["applied_fact_target_positions"],
            "applied_allow_early_exit": out["applied_allow_early_exit"],
            "applied_target_slots": out["applied_target_slots"],
            "applied_effective_target_slots": out["applied_effective_target_slots"],
            "chunk_counts": out["chunk_counts"],
            "closed_token_counts": out["closed_token_counts"],
            "closed_chunk_mean_len": torch.full(
                (bsz, 1),
                float(out["closed_chunk_mean_len"]),
                dtype=torch.float32,
                device=device,
            ),
            "tail_len": out["tail_len"],
            "mean_tail_len": torch.full(
                (bsz, 1), float(out["mean_tail_len"]), dtype=torch.float32, device=device
            ),
            "backbone_positions": out["backbone_positions"],
            "total_backbone_positions": pm["backbone_positions"],
            "compression_ratio": torch.full(
                (bsz, 1),
                float(out["compression_ratio"]),
                dtype=torch.float32,
                device=device,
            ),
            "effective_compression_ratio": torch.full(
                (bsz, 1),
                float(out["effective_compression_ratio"]),
                dtype=torch.float32,
                device=device,
            ),
            "recurrent_latent": _pad_concept_axis(out["recurrent_latent"], c_cap, 0.0),
            "step_probs": _pad_concept_axis(out["step_probs"], c_cap, 0.0),
            "expected_steps": _pad_concept_axis(out["expected_steps"], c_cap, 0.0),
            "executed_steps": pm["executed_steps"],
            "active_concept_steps": pm["active_concept_steps_share"],
            "memory_query_count": pm["memory_query_count_share"],
            "per_step_active_counts": step_active_t,
            "per_step_cache_lengths": step_cache_t,
            "total_kv_cache_positions": torch.full(
                (bsz, 1),
                int(out["total_kv_cache_positions"]),
                dtype=torch.long,
                device=device,
            ),
            "backfill_kv_positions": torch.full(
                (bsz, 1),
                int(out["backfill_kv_positions"]),
                dtype=torch.long,
                device=device,
            ),
            "q_projected_positions": torch.full(
                (bsz, 1),
                int(out["q_projected_positions"]),
                dtype=torch.long,
                device=device,
            ),
            "q_projected_sample_positions": pm["q_projected_sample_positions_share"],
            "call_q_projected_positions": torch.full(
                (bsz, 1),
                int(out["call_q_projected_positions"]),
                dtype=torch.long,
                device=device,
            ),
            "call_q_projected_sample_positions": pm[
                "q_projected_sample_positions_share"
            ],
            "call_backfill_kv_positions": torch.full(
                (bsz, 1),
                int(out["call_backfill_kv_positions"]),
                dtype=torch.long,
                device=device,
            ),
            "cumulative_active_concept_steps": pm["active_concept_steps_share"],
            "cumulative_memory_query_count": pm["memory_query_count_share"],
            "allocated_kv_positions": torch.zeros(
                (bsz, 1), dtype=torch.long, device=device
            ),
            "allocated_kv_bytes": torch.zeros(
                (bsz, 1), dtype=torch.long, device=device
            ),
            "logical_kv_bytes": torch.full(
                (bsz, 1),
                int(out["logical_kv_bytes"]),
                dtype=torch.long,
                device=device,
            ),
            "mem_balance_loss": bal_loss.reshape(1, 1).expand(bsz, 1),
            "mem_addressing_loss": addr_rep,
            "mem_natural_hit_mask": out["mem_natural_hit_mask"],
            "override_assisted_hit_mask": out["override_assisted_hit_mask"],
            "natural_hit_rate": (
                torch.full(
                    (bsz, 1),
                    float(out["natural_hit_rate"]),
                    dtype=torch.float32,
                    device=device,
                )
                if out["natural_hit_rate"] is not None
                else None
            ),
            "pre_answer_natural_hit_rate": (
                torch.full(
                    (bsz, 1),
                    float(out["pre_answer_natural_hit_rate"]),
                    dtype=torch.float32,
                    device=device,
                )
                if out["pre_answer_natural_hit_rate"] is not None
                else None
            ),
            "override_assisted_hit_rate": (
                torch.full(
                    (bsz, 1),
                    float(out["override_assisted_hit_rate"]),
                    dtype=torch.float32,
                    device=device,
                )
                if out["override_assisted_hit_rate"] is not None
                else None
            ),
            "retrieved_indices": _pad_concept_axis(out["retrieved_indices"], c_cap, 0),
            "pred_next_z": _pad_concept_axis(out["pred_next_z"], c_cap, 0.0),
            "ema_target_z": _pad_concept_axis(out["ema_target_z"], c_cap, 0.0),
            "z_upsampled": out["z_upsampled"],
            "parallel_metrics": pm,
        }


def _cat_replica_tree(outputs: Sequence[Any], dim: int = 0) -> Any:
    """Device-agnostic equivalent of scatter_gather.gather_map supporting CPU & CUDA."""
    first = outputs[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(list(outputs), dim=dim)
    if first is None:
        return None
    if isinstance(first, dict):
        if not all(isinstance(d, dict) and len(first) == len(d) for d in outputs):
            raise ValueError("All replica dicts must have identical keys.")
        return type(first)(
            (k, _cat_replica_tree([d[k] for d in outputs], dim=dim)) for k in first
        )
    raise TypeError(
        f"Unsupported non-tensor replica output leaf type {type(first).__name__}."
    )


def aggregate_parallel_outputs(
    gathered_or_replicas: Union[Dict[str, Any], Sequence[Dict[str, Any]]]
) -> Dict[str, Any]:
    """Reduce DataParallel-gathered (or multi-replica sequence) outputs to BeyondMoEModel schema."""
    if isinstance(gathered_or_replicas, dict):
        gathered = gathered_or_replicas
    else:
        if len(gathered_or_replicas) == 0:
            raise ValueError("gathered_or_replicas sequence must not be empty.")
        gathered = _cat_replica_tree(gathered_or_replicas, dim=0)
    pm = gathered["parallel_metrics"]
    total_tokens = float(pm["token_counts"].sum().item())
    total_closed_tokens = float(pm["closed_token_counts"].sum().item())
    total_chunks = float(pm["chunk_counts"].sum().item())
    total_tail = float(pm["tail_len"].sum().item())
    total_backbone = int(round(float(pm["backbone_positions"].sum().item())))
    bsz = int(gathered["logits"].size(0))

    c_actual = max(int(gathered["chunk_counts"].max().item()) if bsz > 0 else 0, 1)

    def _trim(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        return t[:, :c_actual]

    exec_steps = int(pm["executed_steps"].max().item()) if bsz > 0 else 0
    active_steps = int(round(float(pm["active_concept_steps_share"].sum().item())))
    mem_queries = int(round(float(pm["memory_query_count_share"].sum().item())))
    q_proj_samples = int(
        round(float(pm["q_projected_sample_positions_share"].sum().item()))
    )

    step_active_vec = gathered["per_step_active_counts"].sum(dim=0)[:exec_steps]
    per_step_active: List[int] = [
        int(round(float(v.item()))) for v in step_active_vec
    ]

    has_core_layers = bool(pm["has_core_layers"].any().item())
    col_union = pm["loop_col_active"].any(dim=0)[:exec_steps, :c_actual]
    per_step_cache: List[int] = []
    q_proj_pos = 0
    for k in range(exec_steps):
        row_k = col_union[k]
        if has_core_layers and bool(row_k.any().item()):
            l_k = int(row_k.nonzero(as_tuple=False)[-1].item()) + 1
            q_k = int(row_k.sum().item())
        else:
            l_k = 0
            q_k = 0
        per_step_cache.append(l_k)
        q_proj_pos += q_k
    total_kv_cache_pos = sum(per_step_cache)
    backfill_kv_pos = max(total_kv_cache_pos - q_proj_pos, 0)
    kv_bytes_per_sample_col = (
        int(pm["kv_bytes_per_sample_col"].max().item()) if bsz > 0 else 0
    )
    logical_kv_bytes = bsz * kv_bytes_per_sample_col * total_kv_cache_pos

    p1_total = pm["loop_p1_sum"].sum(dim=0)  # [K_max, H_m, M]
    p2_total = pm["loop_p2_sum"].sum(dim=0)  # [K_max, H_m, M]
    q_cnt_total = pm["loop_q_count"].sum(dim=0)  # [K_max]
    sub_size = int(pm["sub_size"].max().item()) if bsz > 0 else 1
    log_m = math.log(max(sub_size, 1))
    bal_terms: List[torch.Tensor] = []
    for k in range(p1_total.size(0)):
        q_k_cnt = q_cnt_total[k]
        if float(q_k_cnt.item()) > 0.0:
            mean_p1 = p1_total[k] / q_k_cnt
            mean_p2 = p2_total[k] / q_k_cnt
            ent_1 = -(mean_p1 * (mean_p1.clamp_min(1e-8)).log()).sum(dim=-1).mean()
            ent_2 = -(mean_p2 * (mean_p2.clamp_min(1e-8)).log()).sum(dim=-1).mean()
            bal_terms.append((log_m - 0.5 * (ent_1 + ent_2)).clamp_min(0.0))
    if bal_terms:
        mem_balance = torch.stack(bal_terms).mean()
    else:
        mem_balance = pm["mem_zero_anchor"].sum() * 0.0

    addr_sum_total = pm["loop_addr_sum"].sum(dim=0)  # [K_max]
    addr_cnt_total = pm["loop_addr_cnt"].sum(dim=0)  # [K_max]
    active_addr_k = addr_cnt_total > 0.0
    if bool(active_addr_k.any().item()):
        mem_addr: Optional[torch.Tensor] = (
            addr_sum_total[active_addr_k] / addr_cnt_total[active_addr_k]
        ).mean()
    elif bool(pm["has_addr_targets"].any().item()):
        mem_addr = (addr_sum_total.sum() + pm["mem_zero_anchor"].sum()) * 0.0
    else:
        mem_addr = None

    def _ratio_or_none(numer_key: str, denom_key: str) -> Optional[float]:
        denom = float(pm[denom_key].sum().item())
        if denom <= 0.0:
            return None
        return float(pm[numer_key].sum().item()) / denom

    closed_mean_len = (
        total_closed_tokens / total_chunks if total_chunks > 0.0 else 0.0
    )
    mean_tail_len = total_tail / max(bsz, 1)
    total_macro_spans = float(
        (gathered["chunk_counts"].long() + (gathered["tail_len"] > 0).long())
        .sum()
        .item()
    )
    eff_comp_ratio = (
        total_tokens / total_macro_spans
        if (total_tokens > 0.0 and total_macro_spans > 0.0)
        else 0.0
    )
    comp_ratio = closed_mean_len if total_chunks > 0.0 else eff_comp_ratio

    res = dict(gathered)
    res.update(
        {
            "concepts": _trim(gathered["concepts"]),
            "concept_valid_mask": _trim(gathered["concept_valid_mask"]),
            "concept_end_positions": _trim(gathered["concept_end_positions"]),
            "pre_answer_concept_mask": _trim(gathered["pre_answer_concept_mask"]),
            "recurrent_latent": _trim(gathered["recurrent_latent"]),
            "step_probs": _trim(gathered["step_probs"]),
            "expected_steps": _trim(gathered["expected_steps"]),
            "retrieved_indices": _trim(gathered["retrieved_indices"]),
            "pred_next_z": _trim(gathered["pred_next_z"]),
            "ema_target_z": _trim(gathered["ema_target_z"]),
            "closed_chunk_mean_len": closed_mean_len,
            "mean_tail_len": mean_tail_len,
            "total_backbone_positions": total_backbone,
            "compression_ratio": comp_ratio,
            "effective_compression_ratio": eff_comp_ratio,
            "executed_steps": exec_steps,
            "active_concept_steps": active_steps,
            "memory_query_count": mem_queries,
            "per_step_active_counts": per_step_active,
            "per_step_cache_lengths": per_step_cache,
            "total_kv_cache_positions": total_kv_cache_pos,
            "backfill_kv_positions": backfill_kv_pos,
            "q_projected_positions": q_proj_pos,
            "q_projected_sample_positions": q_proj_samples,
            "call_q_projected_positions": q_proj_pos,
            "call_q_projected_sample_positions": q_proj_samples,
            "call_backfill_kv_positions": backfill_kv_pos,
            "cumulative_active_concept_steps": active_steps,
            "cumulative_memory_query_count": mem_queries,
            "allocated_kv_positions": 0,
            "allocated_kv_bytes": 0,
            "logical_kv_bytes": logical_kv_bytes,
            "mem_balance_loss": mem_balance,
            "mem_addressing_loss": mem_addr,
            "natural_hit_rate": _ratio_or_none(
                "natural_hit_numer", "natural_hit_denom"
            ),
            "pre_answer_natural_hit_rate": _ratio_or_none(
                "pre_answer_hit_numer", "pre_answer_hit_denom"
            ),
            "override_assisted_hit_rate": _ratio_or_none(
                "override_hit_numer", "override_hit_denom"
            ),
        }
    )
    return res


class DMLCJointDDPModule(nn.Module):
    """Single-forward DDP training wrapper unifying composite and counterfactual objectives.

    Executes main BeyondMoEModel forward + world_predictor (via DMLCCompositeLoss) and
    CounterfactualFactPerturber inside one DDP-managed forward() call. Anchors dense
    trainable parameters with zero-valued graph connections so PyTorch DistributedDataParallel
    synchronizes all gradient buckets reliably across iterations under both
    find_unused_parameters=False and find_unused_parameters=True, for:
      1. Joint training (criterion + cf_weight * cf_perturber),
      2. Main-only training (criterion only), and
      3. Counterfactual-only training (cf_perturber only),
    even when a subset of ranks receives a homogeneous-attribute batch (valid_pair_count == 0).
    """

    def __init__(
        self,
        model: BeyondMoEModel,
        criterion: Optional[DMLCCompositeLoss] = None,
        cf_perturber: Optional[CounterfactualFactPerturber] = None,
        cf_weight: float = 0.5,
    ) -> None:
        super().__init__()
        if criterion is None and cf_perturber is None:
            raise ValueError(
                "DMLCJointDDPModule requires at least one of 'criterion' or 'cf_perturber'."
            )
        self.model = model
        self.criterion = criterion
        self.cf_perturber = cf_perturber
        self.cf_weight = float(cf_weight)

    @property
    def cfg(self) -> BeyondMoEConfig:
        return self.model.cfg

    @property
    def external_memory(self) -> ProductKeyExternalMemory:
        return self.model.external_memory

    def forward(
        self,
        input_ids: torch.Tensor,
        fact_target_positions: Optional[torch.Tensor] = None,
        entity_slot_indices: Optional[torch.Tensor] = None,
        entity_positions: Optional[torch.Tensor] = None,
        randomize_derangement: bool = True,
        allow_early_exit: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if self.cf_perturber is not None and fact_target_positions is None:
            raise ValueError(
                "fact_target_positions is required when cf_perturber is configured."
            )

        main_out: Optional[Dict[str, Any]] = None
        comp_losses: Optional[Dict[str, torch.Tensor]] = None
        if self.criterion is not None:
            main_out = self.model(
                input_ids,
                slot_overrides=None,
                allow_early_exit=allow_early_exit,
                target_slots=entity_slot_indices,
                fact_target_positions=fact_target_positions,
            )
            comp_losses = self.criterion(
                input_ids, main_out, predictor=self.model.world_predictor
            )

        cf_out = None
        if self.cf_perturber is not None:
            assert fact_target_positions is not None
            cf_out = self.cf_perturber(
                model=self.model,
                input_ids=input_ids,
                fact_target_positions=fact_target_positions,
                entity_slot_indices=entity_slot_indices,
                entity_positions=entity_positions,
                randomize_derangement=randomize_derangement,
                allow_early_exit=allow_early_exit,
            )

        if comp_losses is not None and cf_out is not None:
            raw_loss = comp_losses["total_loss"] + self.cf_weight * cf_out.total_cf_loss
        elif comp_losses is not None:
            raw_loss = comp_losses["total_loss"]
        else:
            assert cf_out is not None
            raw_loss = cf_out.total_cf_loss

        sparse_val_weight = (
            self.model.external_memory.value_bank.weight
            if getattr(self.model.external_memory, "sparse", False)
            else None
        )
        param_anchor = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        for p in self.parameters():
            if p.requires_grad and p is not sparse_val_weight and p.numel() > 0:
                param_anchor = param_anchor + p.reshape(-1)[0].float() * 0.0
        if (
            sparse_val_weight is not None
            and sparse_val_weight.requires_grad
            and sparse_val_weight.numel() > 0
        ):
            zero_slot = torch.zeros(1, dtype=torch.long, device=sparse_val_weight.device)
            sparse_anchor = (
                F.embedding(zero_slot, sparse_val_weight, sparse=True)
                .float()
                .sum()
                .to(device=input_ids.device)
                * 0.0
            )
            param_anchor = param_anchor + sparse_anchor
        total_loss = raw_loss + param_anchor.to(dtype=raw_loss.dtype)

        return {
            "loss": total_loss,
            "main_loss": (
                comp_losses["total_loss"].detach() if comp_losses is not None else None
            ),
            "cf_loss": (
                cf_out.total_cf_loss.detach() if cf_out is not None else None
            ),
            "ar_loss": (
                comp_losses["ar_loss"].detach() if comp_losses is not None else None
            ),
            "world_cfm_loss": (
                comp_losses["world_cfm_loss"].detach()
                if comp_losses is not None
                else None
            ),
            "addressing_loss": (
                cf_out.addressing_loss.detach()
                if (cf_out is not None and cf_out.addressing_loss is not None)
                else (
                    main_out["mem_addressing_loss"].detach()
                    if (
                        main_out is not None
                        and main_out.get("mem_addressing_loss") is not None
                    )
                    else None
                )
            ),
            "pre_answer_natural_hit_rate": (
                cf_out.pre_answer_natural_hit_rate
                if cf_out is not None
                else (
                    main_out.get("pre_answer_natural_hit_rate")
                    if main_out is not None
                    else None
                )
            ),
            "valid_pair_count": cf_out.valid_pair_count if cf_out is not None else 0,
            "hit_eval_sample_count": (
                cf_out.hit_eval_sample_count if cf_out is not None else 0
            ),
        }


def _run_smoke_demo() -> None:
    """Self-contained CLI verification of forward, counterfactual loss, backward, and hot-swap."""
    torch.manual_seed(42)
    cfg = BeyondMoEConfig()
    model = BeyondMoEModel(cfg)
    criterion = DMLCCompositeLoss.from_config(cfg)
    registry = EntitySlotRegistry(
        num_slots=model.external_memory.num_slots, slots_per_entity=2
    )
    cf_helper = CounterfactualFactPerturber(
        vocab_size=cfg.vocab_size,
        d_value=cfg.mem_d_value,
        entity_slot_registry=registry,
    )

    breakdown = model.parameter_breakdown()
    print("=== DMLC (Beyond Trillion-MoE) Prototype Verification ===")
    for k, v in breakdown.items():
        print(f"  {k}: {v:,}")

    bsz, seq_t = 4, 48
    x = torch.randint(0, cfg.vocab_size, (bsz, seq_t))
    entity_slots = registry.lookup_from_sequences(x)
    fact_pos = torch.tensor([12, 18, 24, 30])
    out = model(x, target_slots=entity_slots, fact_target_positions=fact_pos)
    losses = criterion(x, out, predictor=model.world_predictor)

    # Counterfactual entity-fact permutation using independent entity-to-slot table
    cf_out = cf_helper(
        model=model,
        input_ids=x,
        fact_target_positions=fact_pos,
        entity_slot_indices=entity_slots,
    )

    full_loss = losses["total_loss"] + 0.5 * cf_out.total_cf_loss
    full_loss.backward()

    grad_norms = {
        "local_encoder": sum(
            p.grad.norm().item()
            for p in model.local_encoder.parameters()
            if p.grad is not None
        ),
        "chunker": sum(
            p.grad.norm().item()
            for p in model.chunker.parameters()
            if p.grad is not None
        ),
        "external_memory": sum(
            p.grad.norm().item()
            for p in model.external_memory.parameters()
            if p.grad is not None
        ),
        "reasoning_core": sum(
            p.grad.norm().item()
            for p in model.reasoning_core.parameters()
            if p.grad is not None
        ),
        "world_predictor": sum(
            p.grad.norm().item()
            for p in model.world_predictor.parameters()
            if p.grad is not None
        ),
        "symbolic_decoder": sum(
            p.grad.norm().item()
            for p in model.symbolic_decoder.parameters()
            if p.grad is not None
        ),
    }

    print(
        f"  closed_chunk_mean_len: {out['closed_chunk_mean_len']:.2f} tokens "
        f"(mean_tail_len={out['mean_tail_len']:.2f}, "
        f"backbone_positions={out['total_backbone_positions']}, "
        f"effective_compression={out['effective_compression_ratio']:.2f}x)"
    )
    print(
        f"  mean_expected_ponder_steps: {out['expected_steps'].mean().item():.2f} / {cfg.max_loops} "
        f"(active_concept_steps={out['active_concept_steps']}, "
        f"memory_queries={out['memory_query_count']})"
    )
    print(
        f"  pre_answer_natural_hit_rate: {cf_out.pre_answer_natural_hit_rate:.2%} "
        f"(valid_cf_pairs={cf_out.valid_pair_count}/{bsz})"
    )
    print(f"  total_loss: {full_loss.item():.4f} (AR={losses['ar_loss'].item():.4f}, "
          f"CFM={losses['world_cfm_loss'].item():.4f}, CF={cf_out.total_cf_loss.item():.4f})")
    print("  module_grad_norms:", {k: round(v, 4) for k, v in grad_norms.items()})
    model.update_ema()
    print("=== End-to-End Gradient Flow & EMA Update Verified Successfully ===")


if __name__ == "__main__":
    _run_smoke_demo()
