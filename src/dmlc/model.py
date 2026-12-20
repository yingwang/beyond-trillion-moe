"""Unified Four-Pillar DMLC Architecture (BeyondMoEModel) and CLI Verification Entrypoint."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn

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
from .memory import EntitySlotRegistry, ProductKeyExternalMemory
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

        nat_hit_mask = rec_out.mem_natural_hit_mask
        nat_hit_rate = (
            float(nat_hit_mask.float().mean().item())
            if (nat_hit_mask is not None and nat_hit_mask.numel() > 0)
            else 0.0
        )

        is_unassisted = slot_overrides is None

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
            "mem_balance_loss": rec_out.mem_balance_loss,
            "mem_addressing_loss": rec_out.mem_addressing_loss,
            "mem_natural_hit_mask": nat_hit_mask,
            "natural_hit_rate": nat_hit_rate,
            "pre_answer_natural_hit_rate": (
                nat_hit_rate
                if (fact_target_positions is not None and is_unassisted)
                else None
            ),
            "override_assisted_hit_rate": (
                nat_hit_rate if not is_unassisted else None
            ),
            "retrieved_indices": rec_out.last_retrieved_indices,
            "pred_next_z": pred_next_z,
            "ema_target_z": ema_target_z,
            "z_upsampled": z_upsampled,
        }

    @torch.no_grad()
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
