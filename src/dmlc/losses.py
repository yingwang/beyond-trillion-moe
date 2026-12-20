"""Pillar D & Pillar A Training Objectives: Anti-Collapse, Ponder KL, Flow Matching,
and Counterfactual Entity/Fact Permutation Helper.
"""

from __future__ import annotations

import contextlib
import inspect
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .concept_chunker import LatentWorldPredictor, build_pre_answer_concept_mask
from .memory import EntitySlotRegistry


@contextlib.contextmanager
def _isolated_no_grad_autocast() -> Iterator[None]:
    """Execute under torch.no_grad() with autocast weight caching disabled.

    In PyTorch AMP scopes with cache_enabled=True, a no-grad forward pass that casts
    FP32 module weights first would otherwise insert non-differentiable cast tensors
    into the thread-local autocast cache, silently severing gradients for subsequent
    grad-enabled forward passes in the same autocast block.
    """
    prev_cache = torch.is_autocast_cache_enabled()
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        if torch.is_autocast_cpu_enabled():
            stack.enter_context(
                torch.autocast(
                    "cpu",
                    dtype=torch.get_autocast_cpu_dtype(),
                    cache_enabled=False,
                )
            )
        if torch.is_autocast_enabled():
            stack.enter_context(
                torch.autocast(
                    "cuda",
                    dtype=torch.get_autocast_gpu_dtype(),
                    cache_enabled=False,
                )
            )
        torch.set_autocast_cache_enabled(False)
        try:
            yield
        finally:
            torch.set_autocast_cache_enabled(prev_cache)


def _verify_causal_forward_output(
    out: Any,
    fact_target_positions: torch.Tensor,
    allow_early_exit: Optional[bool] = None,
    target_slots: Optional[torch.Tensor] = None,
    require_explicit_target_slots: bool = True,
    expect_unassisted: Optional[bool] = None,
) -> None:
    """Verify semantically that a model or wrapper honored causal pre-answer kwargs.

    Catches **kwargs wrappers that pass signature inspection yet silently discard,
    mutate in-place, or override 'fact_target_positions', 'allow_early_exit',
    'use_adaptive_halting', or 'target_slots'.
    """
    if not isinstance(out, dict):
        raise TypeError(
            f"Expected model.forward to return a dict of outputs, got {type(out).__name__}."
        )

    pre_mask = out.get("pre_answer_concept_mask")
    if not isinstance(pre_mask, torch.Tensor):
        raise TypeError(
            "model.forward output is missing 'pre_answer_concept_mask'; "
            "a wrapper may have dropped 'fact_target_positions'."
        )

    if "applied_fact_target_positions" in out:
        applied_pos = out.get("applied_fact_target_positions")
        if (
            not isinstance(applied_pos, torch.Tensor)
            or tuple(applied_pos.shape) != tuple(fact_target_positions.shape)
            or not torch.equal(
                applied_pos.to(device=fact_target_positions.device, dtype=torch.long),
                fact_target_positions.to(dtype=torch.long),
            )
        ):
            raise TypeError(
                "model.forward 'applied_fact_target_positions' does not match the "
                "requested 'fact_target_positions'; a wrapper may have dropped or "
                "mutated 'fact_target_positions'."
            )

    end_pos = out.get("concept_end_positions")
    valid_mask = out.get("concept_valid_mask")
    if not isinstance(end_pos, torch.Tensor) or not isinstance(valid_mask, torch.Tensor):
        raise TypeError(
            "model.forward output must include 'concept_end_positions' and "
            "'concept_valid_mask' to verify causal pre-answer masking."
        )
    expected_mask = build_pre_answer_concept_mask(
        end_pos,
        valid_mask.to(device=end_pos.device),
        fact_target_positions.to(device=end_pos.device),
    )
    if tuple(pre_mask.shape) != tuple(expected_mask.shape) or not torch.equal(
        pre_mask.bool().to(device=end_pos.device), expected_mask.bool()
    ):
        raise TypeError(
            "model.forward 'pre_answer_concept_mask' does not match causal "
            "'concept_end_positions <= fact_target_positions'; wrapper may have "
            "dropped or modified 'fact_target_positions'."
        )

    if allow_early_exit is not None:
        applied_ee = out.get("applied_allow_early_exit")
        if applied_ee is None:
            raise TypeError(
                "model.forward did not confirm 'applied_allow_early_exit'; "
                "a wrapper may have dropped 'allow_early_exit'."
            )
        if isinstance(applied_ee, torch.Tensor):
            ee_ok = applied_ee.numel() > 0 and bool(
                (applied_ee.bool() == bool(allow_early_exit)).all().item()
            )
        else:
            ee_ok = bool(applied_ee) == bool(allow_early_exit)
        if not ee_ok:
            raise TypeError(
                "model.forward 'applied_allow_early_exit' does not match the "
                "requested 'allow_early_exit' (or a wrapper overrode adaptive halting)."
            )

    if target_slots is not None and target_slots.numel() > 0:
        slot_key = (
            "applied_target_slots"
            if require_explicit_target_slots
            else "applied_effective_target_slots"
        )
        if slot_key in out or (
            require_explicit_target_slots and "applied_target_slots" in out
        ):
            applied_slots = out.get(slot_key)
            if (
                not isinstance(applied_slots, torch.Tensor)
                or tuple(applied_slots.shape) != tuple(target_slots.shape)
                or not torch.equal(
                    applied_slots.to(device=target_slots.device, dtype=torch.long),
                    target_slots.to(dtype=torch.long),
                )
            ):
                raise TypeError(
                    f"model.forward '{slot_key}' does not match requested target slots; "
                    "a wrapper may have dropped or modified 'target_slots'."
                )
        if expect_unassisted is True:
            hit_mask = out.get("mem_natural_hit_mask")
            if (
                not isinstance(hit_mask, torch.Tensor)
                or tuple(hit_mask.shape) != tuple(target_slots.shape)
                or out.get("override_assisted_hit_mask") is not None
            ):
                raise TypeError(
                    "model.forward output is missing unassisted 'mem_natural_hit_mask' "
                    "matching 'target_slots'; a wrapper may have dropped 'target_slots' "
                    "or injected 'slot_overrides'."
                )
        elif expect_unassisted is False:
            if _extract_addressing_loss(out) is None:
                raise TypeError(
                    "model.forward output is missing 'mem_addressing_loss' for "
                    "requested target slots; a wrapper may have dropped 'target_slots'."
                )


def _extract_addressing_loss(out: Dict[str, Any]) -> Optional[torch.Tensor]:
    """Extract scalar addressing loss from single-device or DataParallel-gathered dict."""
    pm = out.get("parallel_metrics")
    if isinstance(pm, dict):
        loop_sum = pm.get("loop_addr_sum")
        loop_cnt = pm.get("loop_addr_cnt")
        if isinstance(loop_sum, torch.Tensor) and isinstance(loop_cnt, torch.Tensor):
            s_vec = loop_sum.sum(dim=0)
            c_vec = loop_cnt.sum(dim=0)
            active_k = c_vec > 0.0
            if bool(active_k.any().item()):
                return (s_vec[active_k] / c_vec[active_k]).mean()
            has_tgt = pm.get("has_addr_targets")
            if isinstance(has_tgt, torch.Tensor) and bool(has_tgt.any().item()):
                anchor = pm.get("mem_zero_anchor")
                if isinstance(anchor, torch.Tensor):
                    return s_vec.sum() * 0.0 + anchor.sum() * 0.0
                return s_vec.sum() * 0.0
            return None
    numer = out.get("parallel_addr_loss_numer")
    denom = out.get("parallel_addr_loss_denom")
    if isinstance(numer, torch.Tensor) and isinstance(denom, torch.Tensor):
        return numer.sum() / denom.sum().clamp_min(1.0)
    raw = out.get("mem_addressing_loss")
    if isinstance(raw, torch.Tensor):
        return raw if raw.dim() == 0 else raw.mean()
    return None


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DataParallel / DistributedDataParallel / DMLC adapter (.module / .model) chains."""
    cur: Any = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "module") and isinstance(getattr(cur, "module"), nn.Module):
            cur = cur.module
        elif hasattr(cur, "model") and isinstance(getattr(cur, "model"), nn.Module):
            cur = cur.model
        else:
            break
    return cur


def _accepts_keyword(fn: Any, name: str) -> Tuple[bool, bool]:
    """Return (has_explicit_kwarg, has_var_keyword) for callable fn."""
    sig = inspect.signature(fn)
    has_explicit = name in sig.parameters
    has_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    return has_explicit, has_varkw


def _build_causal_forward_kwargs(
    model: nn.Module,
    fact_target_positions: torch.Tensor,
    allow_early_exit: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build causal keyword args across direct models and **kwargs wrappers.

    Forwards fact_target_positions (and allow_early_exit when specified) whenever
    the outer callable and any unwrapped .module accept them explicitly or via
    **kwargs. Raises TypeError instead of silently dropping fact_target_positions
    when a model or wrapper signature cannot propagate the pre-answer causal mask.
    """
    outer_fn = model.forward if hasattr(model, "forward") else model
    base_model = _unwrap_model(model)
    base_fn = base_model.forward if hasattr(base_model, "forward") else base_model

    outer_pos, outer_varkw = _accepts_keyword(outer_fn, "fact_target_positions")
    base_pos, base_varkw = _accepts_keyword(base_fn, "fact_target_positions")
    if not ((outer_pos or outer_varkw) and (base_pos or base_varkw)):
        raise TypeError(
            "model.forward must accept 'fact_target_positions' (directly or via "
            "**kwargs) to prevent post-answer causal leakage."
        )

    kwargs: Dict[str, Any] = {"fact_target_positions": fact_target_positions}
    if allow_early_exit is not None:
        outer_ee, _ = _accepts_keyword(outer_fn, "allow_early_exit")
        base_ee, _ = _accepts_keyword(base_fn, "allow_early_exit")
        if not ((outer_ee or outer_varkw) and (base_ee or base_varkw)):
            raise TypeError(
                "model.forward must accept 'allow_early_exit' (directly or via "
                "**kwargs) when allow_early_exit is specified."
            )
        kwargs["allow_early_exit"] = allow_early_exit
    return kwargs


def evaluate_pre_answer_hit_rate(
    model: nn.Module,
    input_ids: torch.Tensor,
    fact_target_positions: torch.Tensor,
    target_slots: torch.Tensor,
    allow_early_exit: Optional[bool] = None,
) -> Dict[str, Any]:
    """Evaluate unassisted pre-answer natural hit rate with slot_overrides=None.

    Guarantees zero post-answer concept leakage, zero multi-loop candidate-override
    contamination, semantic verification against keyword-dropping or in-place
    mutating wrappers, and isolated autocast execution that never poisons outer AMP
    weight caches.
    """
    expected_pos = fact_target_positions.detach().clone()
    expected_slots = (
        target_slots.detach().clone() if target_slots is not None else None
    )
    base_model = _unwrap_model(model)
    ext_mem = getattr(base_model, "external_memory", None)
    if (
        expected_slots is not None
        and ext_mem is not None
        and hasattr(ext_mem, "_validate_slot_indices")
    ):
        ext_mem._validate_slot_indices(expected_slots, "target_slots")

    kwargs: Dict[str, Any] = {
        "slot_overrides": None,
        "target_slots": (
            expected_slots.clone() if expected_slots is not None else None
        ),
        **_build_causal_forward_kwargs(
            model,
            fact_target_positions=expected_pos.clone(),
            allow_early_exit=allow_early_exit,
        ),
    }

    with _isolated_no_grad_autocast():
        out = model(input_ids, **kwargs)
        _verify_causal_forward_output(
            out,
            fact_target_positions=expected_pos,
            allow_early_exit=allow_early_exit,
            target_slots=expected_slots,
            require_explicit_target_slots=True,
            expect_unassisted=True,
        )
        has_targets = expected_slots is not None and expected_slots.numel() > 0
        raw_mask = out.get("mem_natural_hit_mask")
        hit_mask = (
            raw_mask
            if (has_targets and isinstance(raw_mask, torch.Tensor) and raw_mask.numel() > 0)
            else None
        )
        fallback_rate = out.get("pre_answer_natural_hit_rate")
        if not has_targets:
            hit_rate: Optional[float] = None
        elif hit_mask is not None:
            hit_rate = float(hit_mask.float().mean().item())
        elif isinstance(fallback_rate, (float, int)):
            hit_rate = float(fallback_rate)
        else:
            hit_rate = 0.0
        return {
            "pre_answer_natural_hit_rate": hit_rate,
            "natural_hit_rate": hit_rate,
            "mem_natural_hit_mask": hit_mask,
            "concept_end_positions": out.get("concept_end_positions"),
            "pre_answer_concept_mask": out.get("pre_answer_concept_mask"),
        }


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
        """Compute VICReg variance and covariance penalties strictly on valid concepts."""
        if z.dim() == 3:
            if valid_mask is not None:
                flat = z[valid_mask.bool()]  # [N_valid, d]; never fall back to padded rows
            else:
                flat = z.reshape(-1, z.size(-1))
        else:
            if valid_mask is not None:
                flat = z[valid_mask.bool().reshape(-1)]
            else:
                flat = z

        num_samples, dim = flat.shape
        if num_samples < 2 or dim == 0:
            zero = z.float().sum() * 0.0
            return zero, zero, zero

        flat_f = flat.float()
        centered = flat_f - flat_f.mean(dim=0, keepdim=True)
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
        """Compute KL(p_{b,c} || p_Geom) averaged strictly over valid concept steps."""
        # step_probs: [B, C, K_max]
        if valid_mask is not None:
            mask_b = valid_mask.bool()
            if not bool(mask_b.any()):
                return step_probs.sum() * 0.0
            probs_valid = step_probs[mask_b]  # [N_valid, K_max]
        else:
            if step_probs.numel() == 0:
                return step_probs.sum() * 0.0
            probs_valid = step_probs.reshape(-1, step_probs.size(-1))

        probs_f = probs_valid.float()
        p_safe = probs_f.clamp_min(1e-8)
        log_p = torch.where(
            probs_f > 0, p_safe.log(), torch.zeros_like(probs_f)
        )
        log_prior = self.log_prior.to(dtype=torch.float32, device=step_probs.device)
        kl_per_pos = (probs_f * (log_p - log_prior.unsqueeze(0))).sum(dim=-1)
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
            vel_anchor = sum(
                (
                    p.reshape(-1)[0].float() * 0.0
                    for p in predictor.parameters()
                    if p.requires_grad
                ),
                torch.zeros((), device=context_h.device, dtype=torch.float32),
            )
            zero = (context_h.float().sum() + pred_next_z.float().sum()) * 0.0 + vel_anchor
            return zero, zero

        mask_b = valid_mask.bool()
        pair_valid = mask_b[:, :-1] & mask_b[:, 1:]  # [B, C_max - 1]
        if not bool(pair_valid.any()):
            vel_anchor = sum(
                (
                    p.reshape(-1)[0].float() * 0.0
                    for p in predictor.parameters()
                    if p.requires_grad
                ),
                torch.zeros((), device=context_h.device, dtype=torch.float32),
            )
            zero = (context_h.float().sum() + pred_next_z.float().sum()) * 0.0 + vel_anchor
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
        cfm_mse = F.mse_loss(pred_vel.float(), target_vel.float())

        # 2. JEPA deterministic point predictor cosine alignment
        cos_sim = F.cosine_similarity(z_hat.float(), z_target.float(), dim=-1)
        jepa_loss = (1.0 - cos_sim).mean()

        return cfm_mse + self.jepa_cosine_weight * jepa_loss, cfm_mse


@dataclass
class CounterfactualLossOutput:
    """Loss terms and addressing diagnostics from counterfactual entity/fact training."""

    total_cf_loss: torch.Tensor
    permuted_ce_loss: torch.Tensor
    sensitivity_margin_loss: torch.Tensor
    mean_kl_shift: torch.Tensor
    addressing_loss: Optional[torch.Tensor] = None
    answer_flip_loss: Optional[torch.Tensor] = None
    natural_hit_rate: Optional[float] = 0.0
    pre_answer_natural_hit_rate: Optional[float] = 0.0
    valid_pair_count: int = 0
    hit_eval_sample_count: int = 0
    addressing_branch_count: int = 0
    grad_addressing_branch_count: int = 0


class CounterfactualFactPerturber(nn.Module):
    """Pillar A Training Helper: Counterfactual Entity/Fact Permutation & Addressing Supervision.

    Prevents dense backbone weights from bypassing external memory via rote memorization:
    1. Resolves target external slots via an independent EntitySlotRegistry (when explicit
       slots are not provided) rather than echoing already-retrieved indices.
    2. Pairs each batch item with a distinct-attribute counterfactual donor (sampled
       randomly across valid distinct donors per step) and skips unchanged pairs.
    3. Applies explicit factorized sub-key addressing supervision so unhit target slots
       receive non-zero addressing gradients, while tracking unassisted natural_hit_rate.
    4. Replaces pure blind KL lower-bound reliance with targeted counterfactual answer
       top-1 flip margin + directional log-odds shift supervision.
    """

    def __init__(
        self,
        vocab_size: int,
        d_value: int,
        kl_margin: float = 0.25,
        flip_margin: float = 0.5,
        sensitivity_weight: float = 0.5,
        addressing_weight: float = 0.5,
        entity_slot_registry: Optional[EntitySlotRegistry] = None,
    ) -> None:
        super().__init__()
        self.kl_margin = kl_margin
        self.flip_margin = flip_margin
        self.sensitivity_weight = sensitivity_weight
        self.addressing_weight = addressing_weight
        self.entity_slot_registry = entity_slot_registry
        # Encodes target attribute token IDs into external memory slot value vectors
        self.fact_value_encoder = nn.Embedding(vocab_size, d_value)
        nn.init.normal_(self.fact_value_encoder.weight, mean=0.0, std=0.5)

    @staticmethod
    def _select_distinct_donors(
        orig_fact_tokens: torch.Tensor, randomize: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select per-sample donor indices prioritizing distinct factual attributes."""
        bsz = orig_fact_tokens.size(0)
        device = orig_fact_tokens.device
        donors = torch.empty(bsz, dtype=torch.long, device=device)

        for b in range(bsz):
            diff_candidates = torch.nonzero(
                orig_fact_tokens != orig_fact_tokens[b], as_tuple=False
            ).flatten()
            if diff_candidates.numel() > 0:
                if randomize and diff_candidates.numel() > 1:
                    choice = int(
                        torch.randint(
                            0, diff_candidates.numel(), (1,), device=device
                        ).item()
                    )
                    donors[b] = diff_candidates[choice]
                else:
                    donors[b] = diff_candidates[0]
            else:
                donors[b] = (b + 1) % bsz

        permuted = orig_fact_tokens[donors]
        changed_mask = permuted != orig_fact_tokens
        return donors, changed_mask

    @staticmethod
    def compute_target_flip_and_shift_loss(
        pred_logits_orig: torch.Tensor,
        pred_logits_cf: torch.Tensor,
        orig_tokens: torch.Tensor,
        cf_tokens: torch.Tensor,
        flip_margin: float = 0.5,
        shift_margin: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute targeted counterfactual top-1 answer flip margin and log-odds shift loss.

        Unlike a blind KL lower bound (which can be satisfied by probability shifts among
        irrelevant non-target tokens without flipping argmax), flip_loss is zero iff
        cf_tokens strictly beats every competing vocabulary token by flip_margin.
        """
        pred_logits_orig = pred_logits_orig.float()
        pred_logits_cf = pred_logits_cf.float()
        n_valid, vocab_size = pred_logits_cf.shape
        row_idx = torch.arange(n_valid, device=pred_logits_cf.device)

        target_logit_cf = pred_logits_cf[row_idx, cf_tokens]
        masked_competitors = pred_logits_cf.clone()
        masked_competitors[row_idx, cf_tokens] = float("-inf")
        best_competitor_cf = masked_competitors.amax(dim=-1)
        flip_loss = F.relu(flip_margin - (target_logit_cf - best_competitor_cf)).mean()

        log_p_orig = F.log_softmax(pred_logits_orig, dim=-1)
        log_p_cf = F.log_softmax(pred_logits_cf, dim=-1)
        cf_log_odds = log_p_cf[row_idx, cf_tokens] - log_p_cf[row_idx, orig_tokens]
        orig_log_odds = (
            log_p_orig[row_idx, cf_tokens] - log_p_orig[row_idx, orig_tokens]
        )
        shift_loss = F.relu(shift_margin - (cf_log_odds - orig_log_odds)).mean()
        return flip_loss, shift_loss

    def forward(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        fact_target_positions: torch.Tensor,
        entity_slot_indices: Optional[torch.Tensor] = None,
        base_logits: Optional[torch.Tensor] = None,
        entity_positions: Optional[torch.Tensor] = None,
        randomize_derangement: bool = True,
        allow_early_exit: Optional[bool] = None,
        base_out: Optional[Dict[str, Any]] = None,
        base_addressing_loss: Optional[torch.Tensor] = None,
    ) -> CounterfactualLossOutput:
        """Run counterfactual permutation pass and compute addressing + flip losses.

        Addressing supervision semantics:
          - Two-branch objective (default when base_logits is None, or when base_out
            or base_addressing_loss is also supplied alongside base_logits):
            L_addr = 0.5 * (L_addr^base + L_addr^cf), supervising both baseline and
            permuted pre-answer queries (addressing_branch_count == 2).
          - Single-branch objective (when only base_logits is supplied without
            base_out or base_addressing_loss): L_addr = L_addr^cf, reusing detached/
            precomputed baseline logits without baseline addressing gradients
            (addressing_branch_count == 1).
        """
        bsz, seq_t = input_ids.shape
        if bsz < 2:
            raise ValueError("Counterfactual permutation requires batch_size >= 2")
        if seq_t < 2:
            raise ValueError("Counterfactual permutation requires seq_len >= 2")

        device = input_ids.device
        batch_arange = torch.arange(bsz, device=device)
        expected_target_pos = fact_target_positions.detach().clamp(0, seq_t - 2).clone()
        answer_pos = expected_target_pos + 1
        orig_fact_tokens = input_ids[batch_arange, answer_pos]  # [B]

        base_model = _unwrap_model(model)
        ext_mem = getattr(base_model, "external_memory", None)
        if entity_slot_indices is None:
            registry = self.entity_slot_registry
            if registry is None:
                num_slots = int(getattr(ext_mem, "num_slots", 256))
                registry = EntitySlotRegistry(num_slots=num_slots, slots_per_entity=1)
            entity_slot_indices = registry.lookup_from_sequences(
                input_ids, entity_positions=entity_positions
            )
        expected_slots = entity_slot_indices.detach().clone()
        if ext_mem is not None and hasattr(ext_mem, "_validate_slot_indices"):
            ext_mem._validate_slot_indices(expected_slots, "entity_slot_indices")

        def _fresh_pos_kw() -> Dict[str, Any]:
            return _build_causal_forward_kwargs(
                model,
                fact_target_positions=expected_target_pos.clone(),
                allow_early_exit=allow_early_exit,
            )

        _ = _fresh_pos_kw()

        donors, changed_mask = self._select_distinct_donors(
            orig_fact_tokens, randomize=randomize_derangement
        )
        permuted_fact_tokens = orig_fact_tokens[donors]
        valid_pair_count = int(changed_mask.sum().item())

        num_ov = expected_slots.size(1)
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
        zero_anchor = (orig_slot_vals.abs().sum() + perm_slot_vals.abs().sum()) * 0.0
        has_targets = expected_slots.numel() > 0

        if valid_pair_count == 0:
            # All samples in batch share identical attribute; skip counterfactual flip/CE
            # while still evaluating clean unassisted pre-answer natural hit rate.
            if has_targets:
                eval_info = evaluate_pre_answer_hit_rate(
                    model=model,
                    input_ids=input_ids,
                    fact_target_positions=expected_target_pos.clone(),
                    target_slots=expected_slots.clone(),
                    allow_early_exit=allow_early_exit,
                )
                raw_homog = eval_info["pre_answer_natural_hit_rate"]
                homog_hit_rate: Optional[float] = (
                    float(raw_homog) if raw_homog is not None else None
                )
                eval_samples = bsz
            else:
                homog_hit_rate = None
                eval_samples = 0
            return CounterfactualLossOutput(
                total_cf_loss=zero_anchor,
                permuted_ce_loss=zero_anchor,
                sensitivity_margin_loss=zero_anchor,
                mean_kl_shift=zero_anchor.detach(),
                addressing_loss=zero_anchor,
                answer_flip_loss=zero_anchor,
                natural_hit_rate=homog_hit_rate,
                pre_answer_natural_hit_rate=homog_hit_rate,
                valid_pair_count=0,
                hit_eval_sample_count=eval_samples,
                addressing_branch_count=0,
                grad_addressing_branch_count=0,
            )

        if base_out is not None:
            _verify_causal_forward_output(
                base_out,
                fact_target_positions=expected_target_pos,
                allow_early_exit=allow_early_exit,
                target_slots=expected_slots if has_targets else None,
                require_explicit_target_slots=False,
            )
            if base_logits is None:
                base_logits = base_out["logits"]
            if base_addressing_loss is None:
                base_addressing_loss = _extract_addressing_loss(base_out)
                if has_targets and base_addressing_loss is None:
                    raise ValueError(
                        "Provided 'base_out' is missing 'mem_addressing_loss' for the "
                        "target entity slots; pass a target-supervised 'base_out', "
                        "supply 'base_addressing_loss' explicitly, or pass 'base_logits' "
                        "alone for single-branch counterfactual addressing."
                    )
        elif base_logits is None:
            base_out = model(
                input_ids,
                slot_overrides=(expected_slots.clone(), orig_slot_vals),
                target_slots=expected_slots.clone(),
                **_fresh_pos_kw(),
            )
            _verify_causal_forward_output(
                base_out,
                fact_target_positions=expected_target_pos,
                allow_early_exit=allow_early_exit,
                target_slots=expected_slots if has_targets else None,
                require_explicit_target_slots=True,
                expect_unassisted=False if has_targets else None,
            )
            base_logits = base_out["logits"]
            if base_addressing_loss is None:
                base_addressing_loss = _extract_addressing_loss(base_out)

        cf_input_ids = input_ids.clone()
        cf_input_ids[batch_arange, answer_pos] = permuted_fact_tokens

        cf_out = model(
            cf_input_ids,
            slot_overrides=(expected_slots.clone(), perm_slot_vals),
            target_slots=expected_slots.clone(),
            **_fresh_pos_kw(),
        )
        _verify_causal_forward_output(
            cf_out,
            fact_target_positions=expected_target_pos,
            allow_early_exit=allow_early_exit,
            target_slots=expected_slots if has_targets else None,
            require_explicit_target_slots=True,
            expect_unassisted=False if has_targets else None,
        )
        cf_logits = cf_out["logits"]

        pred_logits_cf = cf_logits[batch_arange, expected_target_pos, :][
            changed_mask
        ].float()
        pred_logits_orig = base_logits[batch_arange, expected_target_pos, :][
            changed_mask
        ].float()
        cf_targets = permuted_fact_tokens[changed_mask]
        orig_targets = orig_fact_tokens[changed_mask]

        permuted_ce = F.cross_entropy(pred_logits_cf, cf_targets)

        log_p_orig = F.log_softmax(pred_logits_orig, dim=-1)
        log_p_cf = F.log_softmax(pred_logits_cf, dim=-1)
        kl_shift = F.kl_div(
            log_p_cf, log_p_orig, log_target=True, reduction="none"
        ).sum(dim=-1)
        mean_kl = kl_shift.mean()

        flip_loss, shift_loss = self.compute_target_flip_and_shift_loss(
            pred_logits_orig=pred_logits_orig,
            pred_logits_cf=pred_logits_cf,
            orig_tokens=orig_targets,
            cf_tokens=cf_targets,
            flip_margin=self.flip_margin,
            shift_margin=self.kl_margin,
        )
        sens_loss = 0.5 * (flip_loss + shift_loss)

        addr_terms = []
        if base_addressing_loss is not None:
            addr_terms.append(
                base_addressing_loss
                if base_addressing_loss.dim() == 0
                else base_addressing_loss.mean()
            )
        cf_addr_loss = _extract_addressing_loss(cf_out)
        if cf_addr_loss is not None:
            addr_terms.append(cf_addr_loss)
        addr_branch_count = len(addr_terms)
        grad_addr_branch_count = sum(
            1
            for term in addr_terms
            if isinstance(term, torch.Tensor) and term.requires_grad
        )
        addr_loss = (
            sum(addr_terms) / addr_branch_count if addr_branch_count > 0 else zero_anchor
        )

        # Clean unassisted pre-answer natural hit evaluation (slot_overrides=None):
        # run under _isolated_no_grad_autocast() so AMP weight caches are never
        # populated with non-grad cast tensors.
        if not has_targets:
            nat_hit_rate: Optional[float] = None
        else:
            with _isolated_no_grad_autocast():
                reasoning_core = (
                    getattr(base_model, "reasoning_core", None)
                    if model is base_model
                    else None
                )
                if (
                    reasoning_core is not None
                    and base_out is not None
                    and "concepts" in base_out
                    and "concept_valid_mask" in base_out
                ):
                    pre_mask = base_out.get("pre_answer_concept_mask")
                    if (
                        pre_mask is None
                        and base_out.get("concept_end_positions") is not None
                    ):
                        pre_mask = build_pre_answer_concept_mask(
                            base_out["concept_end_positions"],
                            base_out["concept_valid_mask"],
                            expected_target_pos,
                        )
                    unassisted_rec = reasoning_core(
                        base_out["concepts"].detach(),
                        valid_mask=base_out["concept_valid_mask"],
                        slot_overrides=None,
                        allow_early_exit=allow_early_exit,
                        target_slots=expected_slots.clone(),
                        addressing_concept_mask=pre_mask,
                    )
                    hit_mask = unassisted_rec.mem_natural_hit_mask
                    nat_hit_rate = (
                        float(hit_mask.float().mean().item())
                        if (hit_mask is not None and hit_mask.numel() > 0)
                        else 0.0
                    )
                else:
                    eval_info = evaluate_pre_answer_hit_rate(
                        model=model,
                        input_ids=input_ids,
                        fact_target_positions=expected_target_pos.clone(),
                        target_slots=expected_slots.clone(),
                        allow_early_exit=allow_early_exit,
                    )
                    raw_nat = eval_info["pre_answer_natural_hit_rate"]
                    nat_hit_rate = float(raw_nat) if raw_nat is not None else None

        total = (
            permuted_ce
            + self.sensitivity_weight * sens_loss
            + self.addressing_weight * addr_loss
            + zero_anchor
        )
        return CounterfactualLossOutput(
            total_cf_loss=total,
            permuted_ce_loss=permuted_ce,
            sensitivity_margin_loss=sens_loss,
            mean_kl_shift=mean_kl,
            addressing_loss=addr_loss,
            answer_flip_loss=flip_loss,
            natural_hit_rate=nat_hit_rate,
            pre_answer_natural_hit_rate=nat_hit_rate,
            valid_pair_count=valid_pair_count,
            hit_eval_sample_count=bsz if has_targets else 0,
            addressing_branch_count=addr_branch_count,
            grad_addressing_branch_count=grad_addr_branch_count,
        )


class DMLCCompositeLoss(nn.Module):
    """Unified multi-pillar training objective combining AR, Surprisal/Ratio, CFM, Ponder, and VICReg."""

    def __init__(
        self,
        max_loops: int = 6,
        prior_mean_steps: float = 2.8,
        target_compression: float = 5.0,
        w_surprisal: float = 0.25,
        w_ratio: float = 2.0,
        w_cfm: float = 0.5,
        w_ponder: float = 0.05,
        w_vicreg: float = 0.1,
        w_mem_balance: float = 0.02,
        cfg: Optional[Any] = None,
    ) -> None:
        super().__init__()
        if cfg is not None:
            max_loops = int(getattr(cfg, "max_loops", max_loops))
            prior_mean_steps = float(getattr(cfg, "prior_mean_steps", prior_mean_steps))
            target_compression = float(
                getattr(cfg, "target_compression", target_compression)
            )
        self.max_loops = max_loops
        self.prior_mean_steps = prior_mean_steps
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

    @classmethod
    def from_config(cls, cfg: Any, **kwargs: Any) -> "DMLCCompositeLoss":
        """Construct DMLCCompositeLoss directly aligned with a BeyondMoEConfig."""
        return cls(cfg=cfg, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor,
        model_outputs: Dict[str, Any],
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

        # 1. Primary exact next-token autoregressive cross-entropy (guarded for T <= 1)
        if targets.numel() == 0:
            ar_loss = logits.float().sum() * 0.0
            loc_ce = local_logits.float().sum() * 0.0
        else:
            ar_loss = F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, vocab_size), targets.view(-1)
            )
            loc_ce = F.cross_entropy(
                local_logits[:, :-1, :].float().reshape(-1, vocab_size), targets.view(-1)
            )

        # 2. Hard-boundary STE coupled compression ratio Lagrangian penalty
        target_rate = 1.0 / max(self.target_compression, 1.0)
        if boundary_probs.numel() == 0:
            ratio_loss = boundary_probs.float().sum() * 0.0
        else:
            b_ste = model_outputs.get("b_ste")
            if b_ste is None:
                b_hard = model_outputs.get("b_hard")
                if b_hard is not None:
                    b_ste = b_hard + boundary_probs - boundary_probs.detach()
                else:
                    b_ste = boundary_probs
            ratio_loss = (b_ste.float().mean() - target_rate).pow(2)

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
