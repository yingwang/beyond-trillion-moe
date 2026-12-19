"""Comprehensive Unit & Integration Tests for the Four-Pillar DMLC Architecture."""

from __future__ import annotations

import torch
import torch.nn as nn

from dmlc import (
    BeyondMoEConfig,
    BeyondMoEModel,
    CounterfactualFactPerturber,
    DMLCCompositeLoss,
    LoopedReasoningCore,
    PonderKLRegularizer,
    ProductKeyExternalMemory,
    VICRegLoss,
)


def test_product_key_memory_retrieval_and_hot_swap() -> None:
    """Pillar A: Verify O(sqrt(N)) Cartesian retrieval, gradient flow, and zero-shot hot-swap."""
    torch.manual_seed(7)
    mem = ProductKeyExternalMemory(
        d_model=64,
        d_query=32,
        d_value=48,
        num_heads=2,
        sub_codebook_size=32,  # 1,024 total external slots
        top_k0=8,
        top_k=4,
        offload_values_to_cpu=True,
    )
    x = torch.randn(2, 6, 64, requires_grad=True)
    out = mem(x)

    assert out.hidden_states.shape == (2, 6, 64)
    assert out.retrieved_indices.shape == (2, 6, 2, 4)
    assert out.retrieved_indices.min().item() >= 0
    assert out.retrieved_indices.max().item() < 32 * 32
    assert torch.allclose(
        out.routing_weights.sum(dim=-1),
        torch.ones_like(out.routing_weights.sum(dim=-1)),
        atol=1e-5,
    )

    loss = out.hidden_states.pow(2).mean() + 0.1 * out.balance_loss
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert mem.sub_keys_1.grad is not None and mem.sub_keys_1.grad.norm() > 0
    assert mem.sub_keys_2.grad is not None and mem.sub_keys_2.grad.norm() > 0
    assert mem.value_bank.weight.grad is not None and mem.value_bank.weight.grad.norm() > 0

    # Zero-shot fact hot-swap without modifying any dense operator parameter
    mem.eval()
    with torch.no_grad():
        before = mem(x).hidden_states.clone()
        active_slots = out.retrieved_indices.unique()[:6]
        replacement_vals = torch.full((active_slots.numel(), 48), 5.0)
        mem.hot_swap_slots(active_slots, replacement_vals)
        after = mem(x).hidden_states
        assert torch.max(torch.abs(after - before)).item() > 1e-2


def test_looped_reasoning_core_adaptive_halting_and_early_exit() -> None:
    """Pillar B: Verify normalized geometric halting, adaptive depth, and inference early-exit."""
    torch.manual_seed(11)
    core = LoopedReasoningCore(
        d_model=64,
        num_heads=4,
        num_core_layers=2,
        max_loops=8,
        halt_eps=0.10,
        prior_mean_steps=3.0,
    )
    z0 = torch.randn(2, 5, 64, requires_grad=True)
    out = core(z0, allow_early_exit=False)

    assert out.latent_out.shape == (2, 5, 64)
    assert out.step_probs.shape == (2, 5, 8)
    assert torch.allclose(
        out.step_probs.sum(dim=-1), torch.ones(2, 5), atol=1e-5
    )

    # Check PonderKLRegularizer reaches ~0 when matching exact truncated Geometric prior
    ponder_reg = PonderKLRegularizer(max_loops=8, prior_mean_steps=3.0)
    exact_prior = ponder_reg.log_prior.exp().view(1, 1, 8).expand(2, 5, 8)
    assert ponder_reg(exact_prior).item() < 1e-6
    assert ponder_reg(out.step_probs).item() >= 0.0

    # Easy tokens (high halting bias) should exit early in eval mode (< max_loops)
    core.eval()
    with torch.no_grad():
        nn.init.constant_(core.halt_head.bias, 3.0)  # ~0.95 hazard -> exits in 2 steps
        easy_out = core(z0, allow_early_exit=True)
        assert easy_out.executed_steps < 8
        assert easy_out.expected_steps.mean().item() < 1.5

        # Hard tokens (negative halting bias) iterate deep in continuous latent space
        nn.init.constant_(core.halt_head.bias, -3.0)  # ~0.05 hazard -> iterates full depth
        hard_out = core(z0, allow_early_exit=True)
        assert hard_out.executed_steps == 8
        assert hard_out.expected_steps.mean().item() > 6.0


def test_dynamic_chunking_compression_and_strict_zero_causal_leakage() -> None:
    """Pillar C: Prove temporal compression > 1x and exact zero future-token causal leakage."""
    torch.manual_seed(19)
    cfg = BeyondMoEConfig(
        vocab_size=128,
        d_local=64,
        d_model=128,
        min_chunk_len=2,
        max_chunk_len=8,
        target_compression=4.5,
        max_loops=4,
        sub_codebook_size=16,
        mem_top_k0=6,
        mem_top_k=4,
    )
    model = BeyondMoEModel(cfg)
    model.eval()

    bsz, seq_t = 2, 40
    t_cut = 21
    x_orig = torch.randint(0, cfg.vocab_size, (bsz, seq_t))
    x_pert = x_orig.clone()
    # Replace all future tokens strictly after t_cut with completely different tokens
    x_pert[:, t_cut + 1 :] = (x_orig[:, t_cut + 1 :] + 37) % cfg.vocab_size

    with torch.no_grad():
        out_orig = model(x_orig, allow_early_exit=False)
        out_pert = model(x_pert, allow_early_exit=False)

    # 1. Verify dynamic temporal compression occurred
    assert out_orig["compression_ratio"] >= 2.0
    assert out_orig["concepts"].size(1) < seq_t

    # 2. Forward causality: logits at steps 0..t_cut (predicting tokens 1..t_cut+1)
    # MUST be strictly invariant to perturbations at positions > t_cut
    max_logit_diff = torch.max(
        torch.abs(out_orig["logits"][:, : t_cut + 1, :] - out_pert["logits"][:, : t_cut + 1, :])
    ).item()
    assert max_logit_diff < 1e-5, f"Future causal leakage detected: diff={max_logit_diff}"

    # 3. Backward gradient causality: loss on steps <= t_cut must yield exact zero grad
    # on local token embeddings at steps > t_cut
    model.train()
    emb_hook_grads = []

    def _capture_grad(grad: torch.Tensor) -> None:
        emb_hook_grads.append(grad.detach().clone())

    u_emb = model.local_encoder.tok_emb(x_orig)
    u_emb.retain_grad()
    u_emb.register_hook(_capture_grad)

    # Run encoder tail manually from u_emb to check per-position input sensitivity
    h = u_emb
    for blk in model.local_encoder.blocks:
        h = blk(h)
    u_local = model.local_encoder.norm(h)
    chunk_out = model.chunker(x_orig, u_local)
    rec_out = model.reasoning_core(
        chunk_out.concepts, valid_mask=chunk_out.valid_mask, allow_early_exit=False
    )
    pred_z = model.world_predictor.predict_deterministic(rec_out.latent_out)
    logits, _ = model.symbolic_decoder(u_local, pred_z, chunk_out.b_hard)

    prefix_loss = logits[:, : t_cut + 1, :].sum()
    prefix_loss.backward()

    assert len(emb_hook_grads) == 1
    future_grad_norm = emb_hook_grads[0][:, t_cut + 1 :, :].abs().max().item()
    assert future_grad_norm == 0.0, f"Backward causal leakage: {future_grad_norm}"


def test_counterfactual_fact_perturbation_and_world_ode() -> None:
    """Pillar A & C: Verify counterfactual permutation training helper and CFM ODE sampler."""
    torch.manual_seed(29)
    cfg = BeyondMoEConfig(
        vocab_size=96,
        d_local=64,
        d_model=96,
        mem_d_value=64,
        sub_codebook_size=16,
        mem_top_k0=6,
        mem_top_k=4,
        max_loops=3,
    )
    model = BeyondMoEModel(cfg)
    cf_helper = CounterfactualFactPerturber(
        vocab_size=cfg.vocab_size, d_value=cfg.mem_d_value, kl_margin=0.2
    )

    x = torch.randint(0, cfg.vocab_size, (3, 24))
    base_out = model(x)
    fact_positions = torch.tensor([8, 12, 16])
    entity_slots = base_out["retrieved_indices"].reshape(3, -1)[:, :3]

    cf_res = cf_helper(
        model=model,
        input_ids=x,
        fact_target_positions=fact_positions,
        entity_slot_indices=entity_slots,
    )
    assert torch.isfinite(cf_res.total_cf_loss)
    assert cf_res.permuted_ce_loss.item() > 0.0
    cf_res.total_cf_loss.backward()
    assert cf_helper.fact_value_encoder.weight.grad is not None
    assert cf_helper.fact_value_encoder.weight.grad.norm().item() > 0.0

    # Test Conditional Flow Matching midpoint ODE concept trajectory sampling
    sampled_z = model.world_predictor.sample_next_concept_ode(
        base_out["recurrent_latent"], steps=4
    )
    assert sampled_z.shape == base_out["recurrent_latent"].shape
    assert torch.isfinite(sampled_z).all()


def test_vicreg_anti_collapse_and_end_to_end_gradients() -> None:
    """Pillar D & Full System: Verify VICReg collapse detection and full-model gradient flow."""
    torch.manual_seed(42)
    vic = VICRegLoss(std_target=1.0)

    # Constant-collapsed representations must incur high variance penalty (~1.0)
    collapsed = torch.ones(16, 64) * 0.5
    loss_col, var_col, _ = vic(collapsed)
    assert var_col.item() > 0.95
    assert loss_col.item() > 0.95

    # Isotropic unit-variance representations incur near-zero variance penalty
    isotropic = torch.randn(128, 64) * 1.15
    _, var_iso, _ = vic(isotropic)
    assert var_iso.item() < 0.05

    # Full end-to-end forward + composite loss + backward + optimizer step + EMA update
    cfg = BeyondMoEConfig(
        vocab_size=128,
        d_local=64,
        d_model=128,
        max_loops=4,
        sub_codebook_size=16,
        mem_top_k0=6,
        mem_top_k=4,
    )
    model = BeyondMoEModel(cfg)
    criterion = DMLCCompositeLoss(
        max_loops=cfg.max_loops,
        prior_mean_steps=cfg.prior_mean_steps,
        target_compression=cfg.target_compression,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )

    x = torch.randint(0, cfg.vocab_size, (3, 36))
    outputs = model(x)
    loss_dict = criterion(x, outputs, predictor=model.world_predictor)

    for name, val in loss_dict.items():
        assert torch.isfinite(val), f"Non-finite loss {name}: {val}"

    optimizer.zero_grad()
    loss_dict["total_loss"].backward()

    # Every trainable parameter must have a finite gradient; no NaN/Inf anywhere
    missing_grads = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                missing_grads.append(name)
            else:
                assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"
        else:
            assert param.grad is None, f"Frozen EMA param {name} unexpectedly got grad"

    assert not missing_grads, f"Trainable parameters missing gradients: {missing_grads}"

    # Verify EMA target parameters actually update after optimizer.step() + update_ema()
    ema_before = model.ema_local_encoder.tok_emb.weight.detach().clone()
    optimizer.step()
    model.update_ema(decay=0.9)
    ema_after = model.ema_local_encoder.tok_emb.weight.detach()
    assert torch.max(torch.abs(ema_after - ema_before)).item() > 0.0
