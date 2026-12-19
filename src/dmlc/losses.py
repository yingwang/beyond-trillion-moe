"""Pillar D & Pillar A Training Objectives: Anti-Collapse, Ponder KL, Flow Matching,
and Counterfactual Entity/Fact Permutation Helper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .concept_chunker import LatentWorldPredictor


class VICRegLoss(nn.Module):
    """Variance-Invariance-Covariance Regularization preventing latent space collapse.

    Enforces per-dimension standard deviation >= std_target (blocking constant collapse)
    and penalizes off-diagonal sample covariance entries (blocking dimensional collapse).
    """

    def __init__(
        self,
        std_target: float = 1.0,
        var_weight: float = 1.0,
        cov_weight: float = 0.04,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.std_target = std_target
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.eps = eps

    def forward(
        self, z: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute VICReg variance and covariance penalties on [B, C, d] or [N, d]."""
        if z.dim() == 3:
            if valid_mask is not None and int(valid_mask.sum().item()) >= 2:
                flat = z[valid_mask]  # [N_valid, d]
            else:
                flat = z.reshape(-1, z.size(-1))
        else:
            flat = z

        num_samples, dim = flat.shape
        if num_samples < 2:
            zero = z.sum() * 0.0
            return zero, zero, zero

        centered = flat - flat.mean(dim=0, keepdim=True)
        var = centered.pow(2).sum(dim=0) / (num_samples - 1)
        std = torch.sqrt(var + self.eps)
        var_loss = F.relu(self.std_target - std).mean()

        cov = (centered.T @ centered) / (num_samples - 1)  # [d, d]
        off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        cov_loss = off_diag_sq / dim

        total = self.var_weight * var_loss + self.cov_weight * cov_loss
        return total, var_loss, cov_loss


class PonderKLRegularizer(nn.Module):
    """Closed-form KL divergence between halting distribution p_c and truncated Geometric prior."""

    def __init__(self, max_loops: int, prior_mean_steps: float = 3.0) -> None:
        super().__init__()
        self.max_loops = max_loops
        lam = min(max(1.0 / max(prior_mean_steps, 1.01), 1e-3), 0.99)

        prior = []
        surv = 1.0
        for k in range(max_loops):
            if k == max_loops - 1:
                prior.append(surv)
            else:
                prior.append(surv * lam)
                surv *= 1.0 - lam
        prior_tensor = torch.tensor(prior, dtype=torch.float32)
        self.register_buffer("log_prior", torch.log(prior_tensor.clamp_min(1e-12)))

    def forward(
        self, step_probs: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute KL(p_{b,c} || p_Geom) averaged over valid concept steps."""
        # step_probs: [B, C, K_max]
        p_safe = step_probs.clamp_min(1e-8)
        log_p = torch.where(
            step_probs > 0, p_safe.log(), torch.zeros_like(step_probs)
        )
        log_prior = self.log_prior.to(dtype=step_probs.dtype, device=step_probs.device)
        kl_per_pos = (step_probs * (log_p - log_prior.view(1, 1, -1))).sum(dim=-1)

        if valid_mask is not None and valid_mask.any():
            mask_f = valid_mask.to(step_probs.dtype)
            return (kl_per_pos * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        return kl_per_pos.mean()


class ConditionalFlowMatchingLoss(nn.Module):
    """Optimal-Transport Conditional Flow Matching + JEPA cosine alignment on concept trajectories."""

    def __init__(self, jepa_cosine_weight: float = 0.5) -> None:
        super().__init__()
        self.jepa_cosine_weight = jepa_cosine_weight

    def forward(
        self,
        predictor: LatentWorldPredictor,
        context_h: torch.Tensor,
        pred_next_z: torch.Tensor,
        ema_target_z: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Regress velocity field v_psi(z_tau, tau | h_c) toward (Z_bar_{c+1} - eps).

        Transitions c -> c+1 are valid where both chunk c and chunk c+1 exist.
        """
        if context_h.size(1) < 2:
            zero = context_h.sum() * 0.0
            return zero, zero

        pair_valid = valid_mask[:, :-1] & valid_mask[:, 1:]  # [B, C_max - 1]
        if not bool(pair_valid.any()):
            zero = context_h.sum() * 0.0
            return zero, zero

        h_c = context_h[:, :-1, :][pair_valid]  # [N_pairs, d]
        z_hat = pred_next_z[:, :-1, :][pair_valid]  # [N_pairs, d]
        z_target = ema_target_z[:, 1:, :][pair_valid].detach()  # [N_pairs, d]

        # 1. OT-CFM linear interpolation path z_tau = (1 - tau) * eps + tau * z_target
        eps = torch.randn_like(z_target)
        tau = torch.rand(z_target.size(0), 1, device=z_target.device, dtype=z_target.dtype)
        z_tau = (1.0 - tau) * eps + tau * z_target
        target_vel = z_target - eps

        pred_vel = predictor.predict_velocity(z_tau, tau, h_c)
        cfm_mse = F.mse_loss(pred_vel, target_vel)

        # 2. JEPA deterministic point predictor cosine alignment
        cos_sim = F.cosine_similarity(z_hat, z_target, dim=-1)
        jepa_loss = (1.0 - cos_sim).mean()

        return cfm_mse + self.jepa_cosine_weight * jepa_loss, cfm_mse


@dataclass
class CounterfactualLossOutput:
    """Loss terms from counterfactual entity/fact permutation training."""

    total_cf_loss: torch.Tensor
    permuted_ce_loss: torch.Tensor
    sensitivity_margin_loss: torch.Tensor
    mean_kl_shift: torch.Tensor


class CounterfactualFactPerturber(nn.Module):
    """Pillar A Training Helper: Counterfactual Entity/Fact Permutation & Dynamic Slot Injection.

    Prevents dense backbone weights from lowering cross-entropy via rote memorization
    by cyclically permuting target factual attributes across the batch in lockstep with
    dynamic external memory slot overrides, plus enforcing a KL sensitivity margin when
    external slots change under identical input tokens.
    """

    def __init__(
        self,
        vocab_size: int,
        d_value: int,
        kl_margin: float = 0.25,
        sensitivity_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.kl_margin = kl_margin
        self.sensitivity_weight = sensitivity_weight
        # Encodes target attribute token IDs into external memory slot value vectors
        self.fact_value_encoder = nn.Embedding(vocab_size, d_value)
        nn.init.normal_(self.fact_value_encoder.weight, mean=0.0, std=0.5)

    def forward(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        fact_target_positions: torch.Tensor,
        entity_slot_indices: torch.Tensor,
        base_logits: Optional[torch.Tensor] = None,
    ) -> CounterfactualLossOutput:
        """Run counterfactual permutation pass and compute memory-reliance losses.

        Args:
            model: BeyondMoEModel instance accepting (input_ids, slot_overrides=...).
            input_ids: [B, T] original token sequence where input_ids[b, pos_b + 1]
                is the factual attribute token predicted at step pos_b.
            fact_target_positions: [B] token index t where x_{t+1} is a factual attribute
                (must satisfy 0 <= pos_b < T - 1).
            entity_slot_indices: [B, S_ov] external memory slot IDs linked to sample b's entity.
            base_logits: Optional precomputed logits [B, T, V] under original factual slots.
        """
        bsz, seq_t = input_ids.shape
        if bsz < 2:
            raise ValueError("Counterfactual permutation requires batch_size >= 2")

        device = input_ids.device
        batch_arange = torch.arange(bsz, device=device)
        answer_pos = (fact_target_positions + 1).clamp(max=seq_t - 1)
        orig_fact_tokens = input_ids[batch_arange, answer_pos]  # [B]

        # Fixed-point-free cyclic derangement pi(b) = (b + 1) mod B
        perm = torch.roll(batch_arange, shifts=1, dims=0)
        permuted_fact_tokens = orig_fact_tokens[perm]  # [B]

        # Build original and permuted dynamic slot value tables: [B, S_ov, d_value]
        num_ov = entity_slot_indices.size(1)
        orig_slot_vals = (
            self.fact_value_encoder(orig_fact_tokens)
            .unsqueeze(1)
            .expand(bsz, num_ov, -1)
        )
        perm_slot_vals = (
            self.fact_value_encoder(permuted_fact_tokens)
            .unsqueeze(1)
            .expand(bsz, num_ov, -1)
        )

        if base_logits is None:
            base_out = model(
                input_ids, slot_overrides=(entity_slot_indices, orig_slot_vals)
            )
            base_logits = base_out["logits"]

        # Rewrite factual target token in sequence for consistent counterfactual context
        cf_input_ids = input_ids.clone()
        cf_input_ids[batch_arange, answer_pos] = permuted_fact_tokens

        # Note: since answer_pos = fact_target_positions + 1, by strict causality
        # logits at fact_target_positions depend ONLY on tokens <= fact_target_positions
        # (which are identical between input_ids and cf_input_ids!) plus perm_slot_vals!
        cf_out = model(
            cf_input_ids, slot_overrides=(entity_slot_indices, perm_slot_vals)
        )
        cf_logits = cf_out["logits"]

        pred_logits_cf = cf_logits[batch_arange, fact_target_positions, :]  # [B, V]
        permuted_ce = F.cross_entropy(pred_logits_cf, permuted_fact_tokens)

        pred_logits_orig = base_logits[batch_arange, fact_target_positions, :]  # [B, V]
        log_p_orig = F.log_softmax(pred_logits_orig, dim=-1)
        log_p_cf = F.log_softmax(pred_logits_cf, dim=-1)
        kl_shift = F.kl_div(log_p_cf, log_p_orig, log_target=True, reduction="none").sum(
            dim=-1
        )  # [B], KL(p_orig || p_cf)
        mean_kl = kl_shift.mean()
        sens_loss = F.relu(self.kl_margin - kl_shift).mean()

        total = permuted_ce + self.sensitivity_weight * sens_loss
        return CounterfactualLossOutput(
            total_cf_loss=total,
            permuted_ce_loss=permuted_ce,
            sensitivity_margin_loss=sens_loss,
            mean_kl_shift=mean_kl,
        )


class DMLCCompositeLoss(nn.Module):
    """Unified multi-pillar training objective combining AR, Surprisal/Ratio, CFM, Ponder, and VICReg."""

    def __init__(
        self,
        max_loops: int = 8,
        prior_mean_steps: float = 3.0,
        target_compression: float = 6.0,
        w_surprisal: float = 0.25,
        w_ratio: float = 2.0,
        w_cfm: float = 0.5,
        w_ponder: float = 0.05,
        w_vicreg: float = 0.1,
        w_mem_balance: float = 0.02,
    ) -> None:
        super().__init__()
        self.target_compression = target_compression
        self.w_surprisal = w_surprisal
        self.w_ratio = w_ratio
        self.w_cfm = w_cfm
        self.w_ponder = w_ponder
        self.w_vicreg = w_vicreg
        self.w_mem_balance = w_mem_balance

        self.vicreg = VICRegLoss()
        self.ponder_kl = PonderKLRegularizer(
            max_loops=max_loops, prior_mean_steps=prior_mean_steps
        )
        self.cfm_loss = ConditionalFlowMatchingLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        model_outputs: Dict[str, torch.Tensor],
        predictor: LatentWorldPredictor,
    ) -> Dict[str, torch.Tensor]:
        logits = model_outputs["logits"]  # [B, T, V]
        local_logits = model_outputs["local_logits"]  # [B, T, V]
        boundary_probs = model_outputs["boundary_probs"]  # [B, T]
        concepts = model_outputs["concepts"]  # [B, C, d]
        recurrent_out = model_outputs["recurrent_latent"]  # [B, C, d]
        pred_next_z = model_outputs["pred_next_z"]  # [B, C, d]
        ema_target_z = model_outputs["ema_target_z"]  # [B, C, d]
        valid_mask = model_outputs["concept_valid_mask"]  # [B, C]
        step_probs = model_outputs["step_probs"]  # [B, C, K]
        mem_balance = model_outputs["mem_balance_loss"]

        vocab_size = logits.size(-1)
        targets = input_ids[:, 1:].contiguous()

        # 1. Primary exact next-token autoregressive cross-entropy
        ar_loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, vocab_size), targets.view(-1)
        )

        # 2. Local causal surprisal estimator + compression ratio Lagrangian penalty
        loc_ce = F.cross_entropy(
            local_logits[:, :-1, :].reshape(-1, vocab_size), targets.view(-1)
        )
        target_rate = 1.0 / max(self.target_compression, 1.0)
        ratio_loss = (boundary_probs.mean() - target_rate).pow(2)

        # 3. JEPA + Conditional Flow Matching world-state trajectory loss
        world_loss, cfm_mse = self.cfm_loss(
            predictor=predictor,
            context_h=recurrent_out,
            pred_next_z=pred_next_z,
            ema_target_z=ema_target_z,
            valid_mask=valid_mask,
        )

        # 4. Adaptive halting ponder KL regularization
        ponder_loss = self.ponder_kl(step_probs, valid_mask=valid_mask)

        # 5. Anti-collapse VICReg on both pooled input concepts and recurrent outputs
        vic_in, var_in, cov_in = self.vicreg(concepts, valid_mask=valid_mask)
        vic_out, _, _ = self.vicreg(recurrent_out, valid_mask=valid_mask)
        vic_total = 0.5 * (vic_in + vic_out)

        total_loss = (
            ar_loss
            + self.w_surprisal * loc_ce
            + self.w_ratio * ratio_loss
            + self.w_cfm * world_loss
            + self.w_ponder * ponder_loss
            + self.w_vicreg * vic_total
            + self.w_mem_balance * mem_balance
        )

        return {
            "total_loss": total_loss,
            "ar_loss": ar_loss,
            "local_surprisal_loss": loc_ce,
            "ratio_loss": ratio_loss,
            "world_cfm_loss": world_loss,
            "cfm_velocity_mse": cfm_mse,
            "ponder_kl_loss": ponder_loss,
            "vicreg_loss": vic_total,
            "vicreg_var_loss": var_in,
            "vicreg_cov_loss": cov_in,
            "mem_balance_loss": mem_balance,
        }
