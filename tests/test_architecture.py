"""Comprehensive Unit & Integration Tests for the Four-Pillar DMLC Architecture."""

from __future__ import annotations

import torch
import torch.nn as nn

from dmlc import (
    BeyondMoEConfig,
    BeyondMoEModel,
    CounterfactualFactPerturber,
    DMLCCompositeLoss,
    DMLCDataParallelAdapter,
    DMLCJointDDPModule,
    EntitySlotRegistry,
    IncrementalLoopKVCache,
    LoopedReasoningCore,
    PonderKLRegularizer,
    ProductKeyExternalMemory,
    VICRegLoss,
    aggregate_parallel_outputs,
    build_pre_answer_concept_mask,
    evaluate_pre_answer_hit_rate,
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


def test_p1_1_counterfactual_addressing_miss_grad_and_flip_margin() -> None:
    """P1-1: Unhit target slots get addressing gradients; same-fact pairs skip; non-target KL shuffles are caught."""
    import pytest

    torch.manual_seed(19)
    cfg = BeyondMoEConfig(
        vocab_size=128,
        d_local=32,
        d_model=64,
        mem_d_value=24,
        max_loops=3,
        min_chunk_len=2,
        max_chunk_len=4,
        sub_codebook_size=16,
        mem_heads=1,
        mem_top_k0=4,
        mem_top_k=2,
    )
    model = BeyondMoEModel(cfg)
    registry = EntitySlotRegistry(
        num_slots=model.external_memory.num_slots, slots_per_entity=1
    )
    helper = CounterfactualFactPerturber(
        cfg.vocab_size, cfg.mem_d_value, entity_slot_registry=registry
    )

    x = torch.randint(0, 128, (2, 24))
    pos = torch.tensor([14, 14])
    x[:, 15] = torch.tensor([5, 12])

    # Independent registry mapping depends only on entity key, not retrieved_indices
    reg_slots = registry.lookup_from_sequences(x)
    assert reg_slots.shape == (2, 1)
    assert (reg_slots >= 0).all() and (reg_slots < 256).all()

    # Collect all naturally retrieved slot indices across all recurrent passes
    seen_ids = []
    hook = model.external_memory.register_forward_hook(
        lambda mod, args, out: seen_ids.append(out.retrieved_indices.clone())
    )
    base_y = model(x)
    hook.remove()

    hit_slots = base_y["retrieved_indices"][:, 0, 0, :1]
    miss_slots = torch.tensor(
        [
            [
                next(
                    n
                    for n in range(256)
                    if not any((k[i] == n).any() for k in seen_ids)
                )
            ]
            for i in range(2)
        ]
    )

    # 1. Complete retrieval miss MUST still produce addressing gradients & value encoder gradients
    helper.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    cf_miss = helper(model, x, pos, entity_slot_indices=miss_slots)
    assert cf_miss.natural_hit_rate == pytest.approx(0.0)
    assert cf_miss.valid_pair_count == 2
    assert cf_miss.addressing_loss is not None and cf_miss.addressing_loss.item() > 0.0
    cf_miss.total_cf_loss.backward()
    assert model.external_memory.sub_keys_1.grad is not None
    assert model.external_memory.sub_keys_2.grad is not None
    assert model.external_memory.sub_keys_1.grad.norm().item() > 0.0
    assert model.external_memory.sub_keys_2.grad.norm().item() > 0.0
    assert helper.fact_value_encoder.weight.grad is not None
    assert helper.fact_value_encoder.weight.grad.norm().item() > 0.0

    # 2. Identical fact attributes across batch MUST be skipped with zero fake gradient
    x_same = x.clone()
    x_same[:, 15] = 5
    helper.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    cf_same = helper(model, x_same, pos, entity_slot_indices=hit_slots)
    assert cf_same.valid_pair_count == 0
    assert cf_same.total_cf_loss.item() == 0.0
    cf_same.total_cf_loss.backward()
    assert helper.fact_value_encoder.weight.grad.norm().item() == 0.0

    # 3. Non-target probability shuffle [0.9, 0.099, 0.001] -> [0.9, 0.001, 0.099]
    # has KL ~ 0.45 > 0.25, yet argmax did not flip to cf_token=2: flip_loss MUST catch it!
    p_orig = torch.tensor([[0.900, 0.099, 0.001]]).log()
    p_nonflip = torch.tensor([[0.900, 0.001, 0.099]]).log()
    kl_val = torch.nn.functional.kl_div(
        p_nonflip, p_orig, log_target=True, reduction="batchmean"
    ).item()
    assert kl_val > 0.40  # fools a 0.25 blind KL lower bound
    flip_loss, _ = CounterfactualFactPerturber.compute_target_flip_and_shift_loss(
        pred_logits_orig=p_orig,
        pred_logits_cf=p_nonflip,
        orig_tokens=torch.tensor([0]),
        cf_tokens=torch.tensor([2]),
        flip_margin=0.5,
    )
    assert flip_loss.item() > 2.5  # strongly penalizes failure to flip top-1 answer


def test_p1_1_frozen_backbone_hot_swap_qa_flip_and_locality() -> None:
    """P1-1 End-to-End QA: Frozen dense backbone flips target answers via hot_swap_slots with 0% side effects."""
    torch.manual_seed(101)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,  # Deterministic 2-token chunks: [entity, rel] | [filler, query] | [ans, pad]
        num_heads=4,
        num_core_layers=1,
        max_loops=2,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,  # 64 slots
        mem_top_k0=4,
        mem_top_k=2,
    )
    model = BeyondMoEModel(cfg)
    entities = torch.tensor([4, 5, 6, 7])
    attrs = torch.tensor([20, 21, 22, 23])
    rel_tok, filler_tok, query_tok, pad_tok = 10, 11, 12, 0

    registry = EntitySlotRegistry(num_slots=64, slots_per_entity=1)
    entity_slots = registry.lookup(entities)  # [4, 1], distinct coprime-strided slots
    if entity_slots.unique().numel() < 4:
        entity_slots = torch.tensor([[3], [18], [37], [54]])

    val_encoder = nn.Embedding(cfg.vocab_size, cfg.mem_d_value)
    nn.init.orthogonal_(val_encoder.weight)

    opt = torch.optim.AdamW(
        list(model.parameters()) + list(val_encoder.parameters()), lr=1.5e-2
    )

    # Counterfactual training: every step assigns random attribute permutation to entities
    # while writing the matching attribute embeddings into their registered external slots.
    # Because symbolic_window_size=2 cannot reach entity_tok at index 0 from query_tok at index 3,
    # and entity->attr is randomized across steps, the model MUST address external_memory!
    model.train()
    for step in range(80):
        perm = torch.randperm(4)
        cur_attrs = attrs[perm]
        seqs = torch.stack(
            [
                entities,
                torch.full((4,), rel_tok),
                torch.full((4,), filler_tok),
                torch.full((4,), query_tok),
                cur_attrs,
                torch.full((4,), pad_tok),
            ],
            dim=1,
        )  # [4, 6]; query_tok is at t=3 predicting cur_attrs at t=4
        slot_vals = val_encoder(cur_attrs).unsqueeze(1)  # [4, 1, d_val]

        out = model(
            seqs,
            slot_overrides=(entity_slots, slot_vals),
            target_slots=entity_slots,
            fact_target_positions=torch.full((4,), 3, dtype=torch.long),
            allow_early_exit=False,
        )
        qa_ce = torch.nn.functional.cross_entropy(out["logits"][:, 3, :], cur_attrs)
        addr_loss = out["mem_addressing_loss"]
        assert addr_loss is not None
        loss = qa_ce + 0.5 * addr_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

    # Freeze ALL parameters and populate external value_bank via hot_swap_slots (no slot_overrides!)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        base_vals = val_encoder(attrs)  # [4, d_val]
        model.external_memory.hot_swap_slots(entity_slots.squeeze(1), base_vals)

        # Strict pre-answer 4-token prefix evaluation (answer token completely absent from input)
        prefix_seqs = torch.stack(
            [
                entities,
                torch.full((4,), rel_tok),
                torch.full((4,), filler_tok),
                torch.full((4,), query_tok),
            ],
            dim=1,
        )
        base_out = model(prefix_seqs, target_slots=entity_slots, allow_early_exit=False)
        assert base_out["natural_hit_rate"] == 1.0
        base_preds = base_out["logits"][:, 3, :].argmax(dim=-1)
        assert torch.equal(base_preds, attrs), f"Expected {attrs.tolist()}, got {base_preds.tolist()}"

        # Hot-swap each entity one at a time to a new counterfactual attribute:
        # check 100% conditional target flip rate AND 100% unrelated-entity invariance
        flips_succeeded = 0
        unrelated_checks = 0
        unrelated_unchanged = 0

        for target_idx in range(4):
            new_attr = attrs[(target_idx + 2) % 4]
            # Reset bank to base facts, then hot-swap ONLY target_idx's slot
            model.external_memory.hot_swap_slots(entity_slots.squeeze(1), base_vals)
            model.external_memory.hot_swap_slots(
                entity_slots[target_idx],
                val_encoder(new_attr.unsqueeze(0)),
            )

            swapped_out = model(prefix_seqs, allow_early_exit=False)
            swapped_preds = swapped_out["logits"][:, 3, :].argmax(dim=-1)

            if int(swapped_preds[target_idx].item()) == int(new_attr.item()):
                flips_succeeded += 1
            for other_idx in range(4):
                if other_idx != target_idx:
                    unrelated_checks += 1
                    if int(swapped_preds[other_idx].item()) == int(attrs[other_idx].item()):
                        unrelated_unchanged += 1

        assert flips_succeeded == 4, f"Target flip accuracy {flips_succeeded}/4 < 100%"
        assert unrelated_unchanged == unrelated_checks, (
            f"Unrelated entity invariance {unrelated_unchanged}/{unrelated_checks} < 100%"
        )


def test_p1_2_halting_state_freezing_step0_exit_and_incremental_equivalence() -> None:
    """P1-2: Halted states freeze exactly (0 delta), step-1 exit works, and PKM packs active queries only."""
    torch.manual_seed(7)
    mem = ProductKeyExternalMemory(64, 32, 32, 1, 16, 4, 2)
    core = LoopedReasoningCore(64, 4, 2, 6, halt_eps=0.08, external_memory=mem).eval()
    x = torch.randn(1, 2, 64)

    @torch.no_grad()
    def probe(freeze_via_hook: bool):
        states, reads = [], []

        def gate(module, args, out):
            return out.new_tensor([[[5.0], [-5.0]]])

        def state_hook(module, args, out):
            if freeze_via_hook and len(states) >= 1:
                out = out.clone()
                out[:, 0] = states[0][:, 0]
            states.append(out.clone())
            return out

        hooks = [
            core.halt_head.register_forward_hook(gate),
            mem.register_forward_pre_hook(lambda m, a: reads.append(a[0].size(1))),
            core.out_norm.register_forward_hook(state_hook),
        ]
        try:
            return core(x), reads
        finally:
            for h in hooks:
                h.remove()

    a, reads = probe(False)
    b, _ = probe(True)

    # Concept 0 halts after 1 loop (k=0), Concept 1 runs all 6 loops
    assert (a.step_probs > 0).sum(-1).tolist() == [[1, 6]]
    # PKM only receives active unhalted positions: 2 on loop 0, then 1 on loops 1..5
    assert reads == [2, 1, 1, 1, 1, 1]
    assert a.active_concept_steps == 7
    assert a.memory_query_count == 7
    # Halted state is already strictly frozen inside LoopedReasoningCore -> exact 0.0 delta
    assert (a.latent_out - b.latent_out).abs().amax().item() == 0.0

    # Verify batch early-exit matches incremental cached execution AND prefix-by-prefix early-exit
    torch.manual_seed(23)
    z_seq = torch.randn(2, 5, 64)
    core.halt_head.bias.data.fill_(1.6)  # ~0.83 hazard -> mixed early exits within 2-3 steps
    with torch.no_grad():
        out_early = core(z_seq, allow_early_exit=True)
        out_inc = core.forward_incremental(z_seq)
        for c_idx in range(z_seq.size(1)):
            out_pref = core(z_seq[:, : c_idx + 1, :], allow_early_exit=True)
            assert torch.allclose(
                out_early.latent_out[:, c_idx, :],
                out_pref.latent_out[:, c_idx, :],
                atol=1e-5,
            )

    assert out_early.memory_query_count < 2 * 5 * 6
    assert torch.allclose(out_early.latent_out, out_inc.latent_out, atol=1e-5)
    assert out_early.memory_query_count == out_inc.memory_query_count


def test_p1_3_host_cpu_offload_pinning_and_row_sparse_gradients() -> None:
    """P1-3: offload_values_to_cpu pins value_bank on CPU across .to(device); mem_sparse=True yields row-sparse grads."""
    import copy

    torch.manual_seed(31)
    cfg = BeyondMoEConfig(
        vocab_size=64,
        d_local=32,
        d_model=64,
        mem_d_query=16,
        mem_d_value=32,
        sub_codebook_size=16,  # 256 slots
        mem_heads=2,
        mem_top_k0=4,
        mem_top_k=2,
        max_loops=2,
        offload_values_to_cpu=True,
        mem_sparse=True,
    )
    model = BeyondMoEModel(cfg)
    assert model.external_memory.value_bank.weight.device.type == "cpu"

    # Calling .to("meta") on a model copy must migrate dense operators to meta while keeping value_bank on CPU
    meta_copy = copy.deepcopy(model).to("meta")
    assert meta_copy.local_encoder.tok_emb.weight.device.type == "meta"
    assert meta_copy.external_memory.sub_keys_1.device.type == "meta"
    assert meta_copy.external_memory.value_bank.weight.device.type == "cpu"

    # Forward + backward with sparse=True produces sparse COO gradient only for retrieved rows
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    criterion = DMLCCompositeLoss.from_config(cfg)
    dense_opt = torch.optim.AdamW(list(model.dense_parameters()), lr=1e-3)

    bank_before = model.external_memory.value_bank.weight.detach().clone()
    out = model(x)
    loss_dict = criterion(x, out, model.world_predictor)
    loss_dict["total_loss"].backward()

    v_grad = model.external_memory.value_bank.weight.grad
    assert v_grad is not None and v_grad.is_sparse
    coalesced = v_grad.coalesce()
    touched_rows = coalesced.indices()[0].unique()
    assert 0 < touched_rows.numel() < model.external_memory.num_slots

    dense_opt.step()
    updated_count = model.external_memory.step_sparse_value_bank(lr=5e-2)
    assert updated_count == touched_rows.numel()

    bank_after = model.external_memory.value_bank.weight.detach()
    untouched_mask = torch.ones(model.external_memory.num_slots, dtype=torch.bool)
    untouched_mask[touched_rows] = False
    assert torch.equal(bank_before[untouched_mask], bank_after[untouched_mask])
    assert not torch.equal(bank_before[touched_rows], bank_after[touched_rows])


def test_p1_4_sliding_window_no_quadratic_mask_and_segment_pooler_equivalence() -> None:
    """P1-4: Block sliding-window attention uses O(W^2) mask and matches reference + step-by-step ring cache."""
    from dmlc.concept_chunker import ConceptSpanPooler, WindowedSymbolicAttentionLayer

    torch.manual_seed(37)
    window_size = 6
    layer = WindowedSymbolicAttentionLayer(d_local=32, num_heads=4, window_size=window_size).eval()

    # Intercept F.scaled_dot_product_attention to confirm mask is strictly [W, 2W] even at T=128
    import torch.nn.functional as F

    captured_masks = []
    orig_sdpa = F.scaled_dot_product_attention

    def wrapped_sdpa(*args, **kwargs):
        if kwargs.get("attn_mask") is not None:
            captured_masks.append(kwargs["attn_mask"].shape)
        return orig_sdpa(*args, **kwargs)

    F.scaled_dot_product_attention = wrapped_sdpa
    try:
        with torch.no_grad():
            _ = layer(torch.randn(1, 128, 32), torch.randn(1, 128, 32))
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    assert captured_masks == [(window_size, 2 * window_size)]

    for seq_t in [1, 5, 12, 19]:
        v = torch.randn(2, seq_t, 32)
        u = torch.randn(2, seq_t, 32)
        with torch.no_grad():
            out_block = layer(v, u)

            # Compare against step-by-step O(W) ring-cached execution
            step_outs = []
            cache = None
            for t in range(seq_t):
                s_out, cache = layer.forward_step(v[:, t : t + 1], u[:, t : t + 1], cache)
                assert cache[0].size(2) <= window_size - 1
                step_outs.append(s_out)
            out_steps = torch.cat(step_outs, dim=1)

        assert torch.allclose(out_block, out_steps, atol=1e-5), f"Mismatch at T={seq_t}"

    # Verify O(B*T*d) segment scatter-reduction pooler matches explicit per-span softmax reference
    pooler = ConceptSpanPooler(d_local=16, d_model=24).eval()
    u_in = torch.randn(2, 15, 16)
    b_hard = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    with torch.no_grad():
        concepts, valid_mask, counts = pooler(u_in, b_hard=b_hard, b_st=b_hard)
        assert counts.tolist() == [4, 2]
        for b in range(2):
            ends = torch.nonzero(b_hard[b] > 0.5, as_tuple=False).flatten().tolist()
            start = 0
            for c_idx, end_pos in enumerate(ends):
                span_u = u_in[b, start : end_pos + 1]
                w = torch.softmax(pooler.pool_score(span_u).squeeze(-1), dim=0)
                pooled = (w.unsqueeze(-1) * span_u).sum(0)
                ref_z = pooler.norm(pooler.up_proj(pooled) + pooler.end_proj(u_in[b, end_pos]))
                assert torch.allclose(concepts[b, c_idx], ref_z, atol=1e-5)
                start = end_pos + 1


def test_p1_5_default_config_and_composite_loss_alignment() -> None:
    """P1-5: Default BeyondMoEModel and default DMLCCompositeLoss() align and backprop out of the box."""
    torch.manual_seed(43)
    cfg = BeyondMoEConfig()
    model = BeyondMoEModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 24))
    out = model(x)

    default_loss = DMLCCompositeLoss()(x, out, model.world_predictor)
    from_cfg_loss = DMLCCompositeLoss.from_config(cfg)(x, out, model.world_predictor)
    assert torch.isfinite(default_loss["total_loss"])
    assert torch.allclose(
        default_loss["ponder_kl_loss"], from_cfg_loss["ponder_kl_loss"]
    )
    default_loss["total_loss"].backward()


def test_p2_6_ste_hard_boundary_ratio_loss_and_decomposed_compression_metrics() -> None:
    """P2-6: STE ratio_loss catches soft=0.2 vs hard=0.1 mismatch; tail tokens never inflate closed_chunk_mean_len."""
    torch.manual_seed(19)
    cfg = BeyondMoEConfig(
        vocab_size=64,
        d_local=32,
        d_model=64,
        min_chunk_len=2,
        max_chunk_len=10,
        target_compression=5.0,
    )
    model = BeyondMoEModel(cfg)
    criterion = DMLCCompositeLoss.from_config(cfg)

    with torch.no_grad():
        chunk = model.chunker
        chunk.alpha_entropy = 1.0
        chunk.local_vocab_head.weight.zero_()
        chunk.boundary_proj.weight.zero_()
        seq = torch.zeros(1, 100, dtype=torch.long)
        u = model.local_encoder(seq)
        lo, hi = -5.0, 0.0
        for _ in range(22):
            mid = (lo + hi) / 2.0
            chunk.boundary_proj.bias.fill_(mid)
            o_probe = chunk(seq, u)
            if o_probe.boundary_probs.mean().item() < 0.2:
                lo = mid
            else:
                hi = mid

    # Soft boundary mean is ~0.20 (target 1/5), yet hard boundaries fire only every max_chunk_len=10 tokens
    out = model(seq)
    assert abs(out["boundary_probs"].mean().item() - 0.20) < 1e-3
    assert out["closed_chunk_mean_len"] == 10.0
    loss_dict = criterion(seq, out, model.world_predictor)
    # STE ratio loss sees actual hard rate 0.10 vs target 0.20 -> (0.10 - 0.20)^2 == 0.01
    assert abs(loss_dict["ratio_loss"].item() - 0.01) < 1e-5
    loss_dict["ratio_loss"].backward()
    assert model.chunker.boundary_proj.bias.grad is not None
    # Negative gradient pushes bias higher to trigger more boundaries
    assert model.chunker.boundary_proj.bias.grad.item() < -1e-3

    # Sequence of length 19 with max_chunk_len=10 -> 1 closed chunk of len 10 + unclosed tail of len 9
    with torch.no_grad():
        seq19 = torch.zeros(1, 19, dtype=torch.long)
        out19 = model(seq19)
        assert out19["closed_chunk_mean_len"] == 10.0
        assert out19["compression_ratio"] == 10.0
        assert out19["tail_len"].tolist() == [9]
        assert out19["backbone_positions"].tolist() == [1]
        assert out19["effective_compression_ratio"] == 9.5


def test_p2_7_zero_valid_concepts_and_short_sequence_guards() -> None:
    """P2-7: Zero valid concepts never pollute PKM/VICReg/Ponder/CFM; T=1 sequence avoids NaN."""
    torch.manual_seed(7)
    cfg = BeyondMoEConfig(
        vocab_size=64,
        d_local=32,
        d_model=64,
        min_chunk_len=4,
        sub_codebook_size=16,
        mem_top_k0=4,
        mem_top_k=2,
    )
    model = BeyondMoEModel(cfg)
    criterion = DMLCCompositeLoss.from_config(cfg)

    # T=3 < min_chunk_len=4 -> 0 closed concepts across entire batch
    x_short = torch.tensor([[3, 5, 8], [6, 9, 11]])
    out_short = model(x_short)
    assert out_short["concept_valid_mask"].sum().item() == 0
    assert out_short["memory_query_count"] == 0

    ld = criterion(x_short, out_short, model.world_predictor)
    for k, v in ld.items():
        assert torch.isfinite(v), f"Non-finite {k} on 0-concept input"
    assert ld["vicreg_loss"].item() == 0.0
    assert ld["ponder_kl_loss"].item() == 0.0
    assert ld["world_cfm_loss"].item() == 0.0
    assert ld["mem_balance_loss"].item() == 0.0

    ld["total_loss"].backward()
    bank_grad = model.external_memory.value_bank.weight.grad
    assert bank_grad is None or bank_grad.norm().item() == 0.0
    k1_grad = model.external_memory.sub_keys_1.grad
    assert k1_grad is None or k1_grad.norm().item() == 0.0

    # T=1 single-token sequence -> empty AR targets must return finite 0.0 without NaN
    model.zero_grad(set_to_none=True)
    x_len1 = torch.tensor([[4], [9]])
    out_len1 = model(x_len1)
    ld_len1 = criterion(x_len1, out_len1, model.world_predictor)
    for k, v in ld_len1.items():
        assert torch.isfinite(v), f"NaN/Inf in {k} on T=1 sequence"
    assert ld_len1["ar_loss"].item() == 0.0
    assert ld_len1["local_surprisal_loss"].item() == 0.0
    ld_len1["total_loss"].backward()


def test_p2_8_exact_topk_validation_and_meta_reference_configs() -> None:
    """P2-8 & Paper Ledger: Enforce exact top-k condition and verify meta-device 15B & 3.4B parameter counts."""
    import pytest

    # top_k0=2 < min(top_k=3, M=3) must fail unless approximate_topk=True
    with pytest.raises(ValueError, match="Exact Cartesian top-k requires top_k0"):
        ProductKeyExternalMemory(4, 4, 4, 1, 3, 2, 3)

    # With top_k0=3 >= min(3, 3), exact Cartesian search finds global top-3 [0, 3, 6]
    with torch.no_grad():
        pk = ProductKeyExternalMemory(4, 4, 4, 1, 3, 3, 3)
        pk.q_proj.weight.copy_(torch.eye(4))
        pk.sub_keys_1.copy_(torch.tensor([[[3.0, 0.0], [2.0, 0.0], [1.0, 0.0]]]))
        pk.sub_keys_2.copy_(torch.tensor([[[4.0, 0.0], [0.0, 0.0], [-1.0, 0.0]]]))
        q = torch.tensor([[[1.0, -1.0, 1.0, -1.0]]])
        scores = torch.tensor([3, 2, 1])[:, None] + torch.tensor([4, 0, -1])
        assert (
            pk(q).retrieved_indices.flatten().tolist()
            == scores.flatten().topk(3).indices.tolist()
        )
        # Also verify reversed collinear sub-key ordering without tie-breaking coincidence
        pk.sub_keys_1.copy_(torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]]))
        scores_rev = torch.tensor([1, 2, 3])[:, None] + torch.tensor([4, 0, -1])
        assert (
            pk(q).retrieved_indices.flatten().tolist()
            == scores_rev.flatten().topk(3).indices.tolist()
        )

    # Meta-device verification of documented DMLC-3.4B and DMLC-15B reference parameter counts
    with torch.device("meta"):
        core_compact = LoopedReasoningCore(4096, 32, 8, 30)
        assert sum(p.numel() for p in core_compact.parameters()) == 2_399_477_761

        cfg_3_4b = BeyondMoEConfig(
            vocab_size=128256,
            d_local=1536,
            d_model=4096,
            local_enc_layers=4,
            local_dec_layers=4,
            local_num_heads=12,
            symbolic_window_size=256,
            num_heads=32,
            num_core_layers=8,
            core_ffn_mult=2.5,
            max_loops=30,
            mem_heads=4,
            mem_d_query=256,
            mem_d_value=1024,
            sub_codebook_size=8192,
            mem_top_k0=32,
            mem_top_k=16,
        )
        b_compact = BeyondMoEModel(cfg_3_4b).parameter_breakdown()
        assert b_compact["dense_operator_params"] == 3_396_392_964
        assert b_compact["external_memory_value_params"] == 68_719_476_736

        cfg_15b = BeyondMoEConfig(
            vocab_size=128256,
            d_local=2048,
            d_model=6144,
            local_enc_layers=8,
            local_dec_layers=8,
            local_num_heads=16,
            symbolic_window_size=256,
            num_heads=48,
            num_core_layers=16,
            core_ffn_mult=3.875,
            max_loops=30,
            mem_heads=4,
            mem_d_query=256,
            mem_d_value=1024,
            sub_codebook_size=8192,
            mem_top_k0=32,
            mem_top_k=16,
        )
        b_15b = BeyondMoEModel(cfg_15b).parameter_breakdown()
        assert b_15b["dense_operator_params"] == 15_011_934_212
        assert b_15b["external_memory_value_params"] == 68_719_476_736


def test_r2_p1_1_pre_answer_causal_masking_and_unassisted_hit_rate() -> None:
    """R2-P1-1: Pre-answer natural hit rate & addressing loss exclude post-answer concepts and match prefix truncation."""
    torch.manual_seed(42)
    cfg = BeyondMoEConfig()
    model = BeyondMoEModel(cfg)
    registry = EntitySlotRegistry(
        num_slots=model.external_memory.num_slots, slots_per_entity=2
    )
    cf_helper = CounterfactualFactPerturber(
        vocab_size=cfg.vocab_size,
        d_value=cfg.mem_d_value,
        entity_slot_registry=registry,
    )

    x = torch.randint(0, cfg.vocab_size, (4, 48))
    entity_slots = registry.lookup_from_sequences(x)
    fact_pos = torch.tensor([12, 18, 24, 30])

    # 1. Full-sequence unassisted pre-answer evaluation must match per-sample prefix truncation identically
    model.eval()
    with torch.no_grad():
        eval_full = model.evaluate_pre_answer_hit_rate(
            x, fact_target_positions=fact_pos, target_slots=entity_slots, allow_early_exit=False
        )
        prefix_masks = []
        for b in range(4):
            pos_b = int(fact_pos[b].item())
            pref_out = model(
                x[b : b + 1, : pos_b + 1],
                slot_overrides=None,
                target_slots=entity_slots[b : b + 1],
                allow_early_exit=False,
            )
            assert pref_out["mem_natural_hit_mask"] is not None
            prefix_masks.append(pref_out["mem_natural_hit_mask"])
        prefix_hit_mask = torch.cat(prefix_masks, dim=0)
        assert torch.equal(eval_full["mem_natural_hit_mask"], prefix_hit_mask)
        assert eval_full["pre_answer_natural_hit_rate"] == float(
            prefix_hit_mask.float().mean().item()
        )

    # 2. Adversarial test: pick a slot retrieved ONLY by a concept closing strictly after fact_pos[0]
    with torch.no_grad():
        probe_out = model(x[:1], allow_early_exit=False)
        end_pos_0 = probe_out["concept_end_positions"][0]
        valid_0 = probe_out["concept_valid_mask"][0]
        retrieved_0 = probe_out["retrieved_indices"][0]  # [C, H_m, K]
        pre_c = valid_0 & (end_pos_0 <= fact_pos[0])
        post_c = valid_0 & (end_pos_0 > fact_pos[0])
        assert bool(post_c.any()), "Expected at least one concept closing after fact_pos[0]"
        pre_set = set(retrieved_0[pre_c].reshape(-1).tolist()) if bool(pre_c.any()) else set()
        post_candidates = [
            s for s in retrieved_0[post_c].reshape(-1).tolist() if s not in pre_set
        ]
        assert len(post_candidates) > 0
        adv_slot = torch.tensor([[post_candidates[0]]], dtype=torch.long)

        # Unmasked full sequence sees the post-answer hit (1.0), whereas pre-answer masked is strictly 0.0
        unmasked_adv = model(x[:1], target_slots=adv_slot, allow_early_exit=False)
        masked_adv = model(
            x[:1],
            target_slots=adv_slot,
            fact_target_positions=fact_pos[:1],
            allow_early_exit=False,
        )
        helper_adv = evaluate_pre_answer_hit_rate(
            model, x[:1], fact_pos[:1], adv_slot, allow_early_exit=False
        )
        assert unmasked_adv["natural_hit_rate"] == 1.0
        assert masked_adv["pre_answer_natural_hit_rate"] == 0.0
        assert helper_adv["pre_answer_natural_hit_rate"] == 0.0

        # 2D per-fact target positions [B, 2]: slot hit allowed for pos=47, blocked for pos=12
        pos_2d = torch.tensor([[12, 47]], dtype=torch.long)
        slots_2d = adv_slot.expand(1, 2)
        mask_2d = build_pre_answer_concept_mask(
            probe_out["concept_end_positions"], probe_out["concept_valid_mask"], pos_2d
        )
        assert mask_2d.shape == (1, probe_out["concepts"].size(1), 2)
        out_2d = model(
            x[:1],
            target_slots=slots_2d,
            fact_target_positions=pos_2d,
            allow_early_exit=False,
        )
        assert out_2d["mem_natural_hit_mask"].tolist() == [[False, True]]

    # 3. Ensure addressing loss receives zero post-answer gradient when no concept closes <= t_ans
    model.train()
    model.zero_grad(set_to_none=True)
    early_pos = torch.zeros(1, dtype=torch.long)  # t_ans=0 < min_chunk_len-1 => 0 pre-answer concepts
    out_zero_pre = model(
        x[:1], target_slots=adv_slot, fact_target_positions=early_pos, allow_early_exit=False
    )
    assert out_zero_pre["mem_addressing_loss"] is not None
    assert out_zero_pre["mem_addressing_loss"].item() == 0.0
    out_zero_pre["mem_addressing_loss"].backward()
    k1_grad = model.external_memory.sub_keys_1.grad
    assert k1_grad is None or k1_grad.norm().item() == 0.0

    # Counterfactual perturber reports unassisted pre-answer hit rate without override contamination
    model.zero_grad(set_to_none=True)
    cf_out = cf_helper(model, x, fact_target_positions=fact_pos, entity_slot_indices=entity_slots)
    assert cf_out.pre_answer_natural_hit_rate == eval_full["pre_answer_natural_hit_rate"]


def test_r2_p1_2_reviewer_probe_logical_vs_physical_halting_equivalence() -> None:
    """R2-P1-2: Verify exact 3-way halting equivalence (batch early-exit, full-loop logical-freeze, incremental) vs fixed-depth."""
    torch.manual_seed(7)
    mem = ProductKeyExternalMemory(64, 32, 32, 1, 16, 4, 2)
    core = LoopedReasoningCore(64, 4, 2, 6, halt_eps=0.08, external_memory=mem).eval()
    core.halt_head.bias.data.fill_(1.6)

    torch.manual_seed(23)
    z_seq = torch.randn(2, 5, 64)

    with torch.no_grad():
        out_early = core(z_seq, allow_early_exit=True)
        out_full_ref = core(
            z_seq, use_adaptive_halting=True, physical_early_exit=False
        )
        out_inc = core.forward_incremental(z_seq)
        out_fixed = core(z_seq, allow_early_exit=False)

    # All three adaptive-halting paths execute the exact same 20 memory queries and agree to ~1e-6
    assert out_early.memory_query_count == 20
    assert out_full_ref.executed_steps == 6
    assert out_full_ref.memory_query_count == 20
    assert out_inc.memory_query_count == 20

    assert (out_early.latent_out - out_full_ref.latent_out).abs().amax().item() == 0.0
    assert (out_early.step_probs - out_full_ref.step_probs).abs().amax().item() == 0.0
    assert (out_early.latent_out - out_inc.latent_out).abs().amax().item() < 1e-6
    assert (out_early.step_probs - out_inc.step_probs).abs().amax().item() < 1e-6

    # Fixed-depth unhalted mode (allow_early_exit=False) disables threshold halting and runs all 60 queries
    assert out_fixed.executed_steps == 6
    assert out_fixed.memory_query_count == 60
    assert (out_fixed.latent_out - out_early.latent_out).abs().amax().item() > 1e-2


def test_r2_p1_3_bf16_cpu_autocast_forward_losses_and_backward() -> None:
    """R2-P1-3: FP32 BeyondMoEModel runs forward + composite & counterfactual losses + backward cleanly under CPU BF16 autocast."""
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

    x = torch.randint(0, cfg.vocab_size, (4, 48))
    slots = registry.lookup_from_sequences(x)
    fact_pos = torch.tensor([12, 18, 24, 30])

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, target_slots=slots, fact_target_positions=fact_pos)
        assert bool((out["tail_len"] > 0).any()), "Expected unclosed tail spans in BF16 autocast test"
        loss_dict = criterion(x, out, model.world_predictor)
        cf_out = cf_helper(
            model=model,
            input_ids=x,
            fact_target_positions=fact_pos,
            entity_slot_indices=slots,
        )
        total_loss = loss_dict["total_loss"] + 0.5 * cf_out.total_cf_loss

    assert torch.isfinite(total_loss)
    total_loss.backward()

    grad_count = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            grad_count += 1
            assert torch.isfinite(p.grad).all(), f"Non-finite BF16 autocast gradient in {name}"
    assert grad_count > 0


def test_r2_p2_4_incremental_true_kv_cache_projection_count_and_step_mlp_reuse() -> None:
    """R2-P2-4: forward_incremental projects exact C*K positions (no O(C^2) prefix re-projection) and caches step_mlp."""
    torch.manual_seed(17)
    mem = ProductKeyExternalMemory(64, 32, 32, 1, 16, 4, 2)
    core3 = LoopedReasoningCore(
        d_model=64, num_heads=4, num_core_layers=2, max_loops=3, halt_eps=0.0, external_memory=mem
    ).eval()
    z8 = torch.randn(1, 8, 64)

    qkv_positions = []
    step_mlp_calls = []
    h_qkv = core3.layers[0].attn.qkv.register_forward_pre_hook(
        lambda m, a: qkv_positions.append(int(a[0].size(1)))
    )
    h_mlp = core3.step_mlp.register_forward_pre_hook(
        lambda m, a: step_mlp_calls.append(int(a[0].size(0)))
    )
    try:
        with torch.no_grad():
            inc_out_1 = core3.forward_incremental(z8)
            assert sum(qkv_positions) == 24  # 8 concepts * 3 loops = 24 (down from 132)
            assert all(p == 1 for p in qkv_positions)
            assert len(step_mlp_calls) == 1  # single precomputed table pass (down from 24)

            # Second eval call reuses cached step_mlp modulations (0 new step_mlp invocations)
            inc_out_2 = core3.forward_incremental(z8)
            assert len(step_mlp_calls) == 1
            ref_out = core3(z8, allow_early_exit=True)
            assert (inc_out_1.latent_out - ref_out.latent_out).abs().amax().item() < 5e-6
            assert torch.equal(inc_out_1.latent_out, inc_out_2.latent_out)

            # In-place weight mutation automatically invalidates signature and recomputes once
            core3.step_mlp[0].bias.add_(0.01)  # type: ignore[union-attr]
            _ = core3.forward_incremental(z8)
            assert len(step_mlp_calls) == 2
    finally:
        h_qkv.remove()
        h_mlp.remove()

    # Also verify mixed early-exit backfill: earlier concepts halt at loop 1, later concepts run deeper
    core6 = LoopedReasoningCore(
        d_model=64, num_heads=4, num_core_layers=2, max_loops=6, halt_eps=0.08, external_memory=mem
    ).eval()
    z_mixed = torch.randn(2, 8, 64)
    mixed_depths = [1, 1, 1, 4, 1, 1, 2, 6]
    inc_sched = iter(
        8.0 if k == n else -8.0
        for n in mixed_depths
        for k in range(1, min(n, 5) + 1)
    )
    mixed_qkv_pos: list[int] = []
    mixed_kv_pos: list[int] = []
    h_inc_halt = core6.halt_head.register_forward_hook(
        lambda m, a, o: torch.full_like(o, next(inc_sched))
    )
    h_mixed = core6.layers[0].attn.qkv.register_forward_pre_hook(
        lambda m, a: mixed_qkv_pos.append(int(a[0].size(1)))
    )
    orig_proj_kv = core6.layers[0].attn.project_kv

    def wrapped_proj_kv(x_bf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mixed_kv_pos.append(int(x_bf.size(1)))
        return orig_proj_kv(x_bf)

    core6.layers[0].attn.project_kv = wrapped_proj_kv  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            out_inc_mixed = core6.forward_incremental(z_mixed)
    finally:
        h_mixed.remove()
        h_inc_halt.remove()
        core6.layers[0].attn.project_kv = orig_proj_kv  # type: ignore[method-assign]

    batch_step_it = iter(range(1, 6))
    depth_tensor = torch.tensor(mixed_depths, dtype=torch.long).view(1, 8, 1)
    h_batch_halt = core6.halt_head.register_forward_hook(
        lambda m, a, o: torch.where(
            depth_tensor == next(batch_step_it),
            torch.full_like(o, 8.0),
            torch.full_like(o, -8.0),
        )
    )
    try:
        with torch.no_grad():
            out_batch = core6(z_mixed, allow_early_exit=True)
    finally:
        h_batch_halt.remove()

    assert out_inc_mixed.backfill_kv_positions > 0
    assert sum(mixed_kv_pos) == out_inc_mixed.backfill_kv_positions
    assert sum(mixed_qkv_pos) == out_inc_mixed.q_projected_positions == sum(mixed_depths)
    assert out_inc_mixed.per_step_cache_lengths == out_batch.per_step_cache_lengths == [8, 8, 8, 8, 8, 8]
    assert out_inc_mixed.total_kv_cache_positions == out_batch.total_kv_cache_positions == 48
    assert (out_batch.latent_out - out_inc_mixed.latent_out).abs().amax().item() < 5e-6
    assert out_batch.memory_query_count == out_inc_mixed.memory_query_count == 2 * sum(mixed_depths)


def test_r2_p5_multiseed_strict_pre_answer_hot_swap_stability() -> None:
    """R2-P5: Across seeds 0..9, strict pre-answer prefix hot-swap achieves reliable conditional flips & invariance."""
    entities = torch.tensor([4, 5, 6, 7])
    attrs = torch.tensor([20, 21, 22, 23])
    rel_tok, filler_tok, query_tok, pad_tok = 10, 11, 12, 0
    prefix_seqs = torch.stack(
        [
            entities,
            torch.full((4,), rel_tok),
            torch.full((4,), filler_tok),
            torch.full((4,), query_tok),
        ],
        dim=1,
    )
    target_pos = torch.full((4,), 3, dtype=torch.long)

    total_hits = 0
    total_base_ok = 0
    total_cond_flips = 0
    total_cond_invariance = 0
    full_pass_seeds = 0

    for seed in range(10):
        torch.manual_seed(seed)
        cfg = BeyondMoEConfig(
            vocab_size=32,
            d_local=32,
            d_model=48,
            local_enc_layers=1,
            local_dec_layers=1,
            symbolic_window_size=2,
            min_chunk_len=2,
            max_chunk_len=2,
            num_heads=4,
            num_core_layers=1,
            max_loops=2,
            mem_heads=1,
            mem_d_query=24,
            mem_d_value=32,
            sub_codebook_size=8,
            mem_top_k0=4,
            mem_top_k=2,
        )
        model = BeyondMoEModel(cfg)
        registry = EntitySlotRegistry(num_slots=64, slots_per_entity=1)
        entity_slots = registry.lookup(entities)
        if entity_slots.unique().numel() < 4:
            entity_slots = torch.tensor([[3], [18], [37], [54]])

        val_encoder = nn.Embedding(cfg.vocab_size, cfg.mem_d_value)
        nn.init.orthogonal_(val_encoder.weight)
        opt = torch.optim.AdamW(
            list(model.parameters()) + list(val_encoder.parameters()), lr=1.5e-2
        )

        model.train()
        for _ in range(80):
            perm = torch.randperm(4)
            cur_attrs = attrs[perm]
            seqs = torch.stack(
                [
                    entities,
                    torch.full((4,), rel_tok),
                    torch.full((4,), filler_tok),
                    torch.full((4,), query_tok),
                    cur_attrs,
                    torch.full((4,), pad_tok),
                ],
                dim=1,
            )
            slot_vals = val_encoder(cur_attrs).unsqueeze(1)
            out = model(
                seqs,
                slot_overrides=(entity_slots, slot_vals),
                target_slots=entity_slots,
                fact_target_positions=target_pos,
                allow_early_exit=False,
            )
            qa_ce = torch.nn.functional.cross_entropy(out["logits"][:, 3, :], cur_attrs)
            loss = qa_ce + 0.5 * out["mem_addressing_loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            base_vals = val_encoder(attrs)
            model.external_memory.hot_swap_slots(entity_slots.squeeze(1), base_vals)
            base_out = model(
                prefix_seqs,
                slot_overrides=None,
                target_slots=entity_slots,
                allow_early_exit=False,
            )
            hits = int(base_out["mem_natural_hit_mask"].sum().item())
            base_preds = base_out["logits"][:, 3, :].argmax(dim=-1)
            base_ok_mask = base_preds == attrs
            base_ok = int(base_ok_mask.sum().item())

            cond_flips = 0
            cond_inv = 0
            for t_idx in range(4):
                new_attr = attrs[(t_idx + 2) % 4]
                model.external_memory.hot_swap_slots(entity_slots.squeeze(1), base_vals)
                model.external_memory.hot_swap_slots(
                    entity_slots[t_idx], val_encoder(new_attr.unsqueeze(0))
                )
                sw_out = model(prefix_seqs, slot_overrides=None, allow_early_exit=False)
                sw_preds = sw_out["logits"][:, 3, :].argmax(dim=-1)
                if bool(base_ok_mask[t_idx].item()) and int(sw_preds[t_idx].item()) == int(new_attr.item()):
                    cond_flips += 1
                for o_idx in range(4):
                    if (
                        o_idx != t_idx
                        and bool(base_ok_mask[o_idx].item())
                        and int(sw_preds[o_idx].item()) == int(attrs[o_idx].item())
                    ):
                        cond_inv += 1

            total_hits += hits
            total_base_ok += base_ok
            total_cond_flips += cond_flips
            total_cond_invariance += cond_inv
            if hits == 4 and base_ok == 4 and cond_flips == 4 and cond_inv == 12:
                full_pass_seeds += 1

    assert total_hits == 40
    assert total_base_ok == 40
    assert total_cond_flips == 40
    assert total_cond_invariance == 120
    assert full_pass_seeds == 10


def test_r3_p1_wrapper_causal_pre_answer_mask_and_metric_boundaries() -> None:
    """R3-P1: DataParallel / *args,**kwargs wrappers enforce pre-answer mask and separate metric boundaries."""
    import pytest

    torch.manual_seed(42)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,
        num_heads=4,
        num_core_layers=1,
        max_loops=2,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    m = BeyondMoEModel(cfg).eval()

    class KwargsPassThroughWrapper(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, *inputs: object, **kwargs: object) -> object:
            return self.module(*inputs, **kwargs)

    class IncompatibleNoKwargsWrapper(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, input_ids: torch.Tensor) -> object:
            return self.module(input_ids)

    x = torch.tensor([[4, 10, 11, 12, 20, 0], [5, 13, 11, 12, 21, 0]], dtype=torch.long)

    # 1. Target at position 0 (first concept closes at pos >= 1): true pre-answer hits MUST be 0
    full_unmasked = m(x)
    post_slots_p0 = full_unmasked["retrieved_indices"][:, -1, 0, :1].detach().clone()
    p0 = torch.zeros(2, dtype=torch.long)
    cf = CounterfactualFactPerturber(cfg.vocab_size, cfg.mem_d_value)

    for wrapped in (m, nn.DataParallel(m), KwargsPassThroughWrapper(m)):
        m.zero_grad(set_to_none=True)
        stats = evaluate_pre_answer_hit_rate(wrapped, x, p0, post_slots_p0)
        assert stats["pre_answer_natural_hit_rate"] == 0.0
        assert int(stats["pre_answer_concept_mask"].sum().item()) == 0

        cf_out = cf(wrapped, x, p0, post_slots_p0, randomize_derangement=False)
        assert cf_out.pre_answer_natural_hit_rate == 0.0
        assert cf_out.addressing_loss.item() == 0.0
        cf_out.addressing_loss.backward()
        grad = m.external_memory.sub_keys_1.grad
        assert grad is None or grad.norm().item() == 0.0

    # 2. Target at position 3 vs truncated prefix x[:, :4]: wrappers must match direct & prefix
    p3 = torch.full((2,), 3, dtype=torch.long)
    post_slots_p3 = full_unmasked["retrieved_indices"][:, -1, 0, :2].detach().clone()
    prefix_stats = evaluate_pre_answer_hit_rate(m, x[:, :4], p3, post_slots_p3, allow_early_exit=False)

    m.zero_grad(set_to_none=True)
    direct_cf = cf(m, x, p3, post_slots_p3, randomize_derangement=False)
    direct_cf.addressing_loss.backward()
    assert m.external_memory.sub_keys_1.grad is not None
    direct_grad = m.external_memory.sub_keys_1.grad.detach().clone()

    for wrapped in (nn.DataParallel(m), KwargsPassThroughWrapper(m)):
        w_stats = evaluate_pre_answer_hit_rate(
            wrapped, x, p3, post_slots_p3, allow_early_exit=False
        )
        assert w_stats["pre_answer_natural_hit_rate"] == prefix_stats["pre_answer_natural_hit_rate"]
        assert torch.equal(w_stats["mem_natural_hit_mask"], prefix_stats["mem_natural_hit_mask"])

        m.zero_grad(set_to_none=True)
        w_cf = cf(wrapped, x, p3, post_slots_p3, randomize_derangement=False)
        assert abs(w_cf.addressing_loss.item() - direct_cf.addressing_loss.item()) < 1e-6
        assert w_cf.pre_answer_natural_hit_rate == direct_cf.pre_answer_natural_hit_rate
        w_cf.addressing_loss.backward()
        assert m.external_memory.sub_keys_1.grad is not None
        assert (m.external_memory.sub_keys_1.grad - direct_grad).abs().amax().item() < 1e-6

    # Incompatible wrapper without fact_target_positions or **kwargs must fail loudly
    bad_wrapped = IncompatibleNoKwargsWrapper(m)
    with pytest.raises(TypeError):
        evaluate_pre_answer_hit_rate(bad_wrapped, x, p3, post_slots_p3)
    with pytest.raises(TypeError):
        cf(bad_wrapped, x, p3, post_slots_p3)

    # 3. Metric boundary separation: slot_overrides must NOT populate pre_answer_natural_hit_rate
    x1 = x[:1, :4]
    p1 = torch.tensor([3], dtype=torch.long)
    pre_hit_slot = m(x1)["retrieved_indices"][:, 0, 0, :1].detach().clone()
    v_ov = torch.randn(1, 1, cfg.mem_d_value, generator=torch.Generator().manual_seed(11))

    unassisted_eval = m.evaluate_pre_answer_hit_rate(x1, p1, pre_hit_slot)
    unassisted_fwd = m(x1, slot_overrides=None, target_slots=pre_hit_slot, fact_target_positions=p1)
    assisted_fwd = m(
        x1, slot_overrides=(pre_hit_slot, v_ov), target_slots=pre_hit_slot, fact_target_positions=p1
    )
    assert unassisted_eval["pre_answer_natural_hit_rate"] == 1.0
    assert unassisted_fwd["pre_answer_natural_hit_rate"] == 1.0
    assert unassisted_fwd["override_assisted_hit_rate"] is None
    assert assisted_fwd["pre_answer_natural_hit_rate"] is None
    assert assisted_fwd["override_assisted_hit_rate"] is not None

    # 4. Homogeneous-attribute batch (valid_pair_count == 0) still evaluates true pre-answer hit rate
    x_homog = torch.tensor([[4, 10, 11, 12, 20, 0], [4, 10, 11, 12, 20, 0]], dtype=torch.long)
    homog_slots = pre_hit_slot.expand(2, 1).contiguous()
    homog_cf = cf(m, x_homog, p3, homog_slots, randomize_derangement=False)
    assert homog_cf.valid_pair_count == 0
    assert homog_cf.hit_eval_sample_count == 2
    assert homog_cf.pre_answer_natural_hit_rate == 1.0


def test_r3_p2_position_dependent_kv_cache_schedules_and_streaming_persistence() -> None:
    """R3-P2: Exact position-dependent L_k cache counts, K/V-only backfill, and persistent streaming cache."""
    import pytest

    torch.manual_seed(12)
    mem = ProductKeyExternalMemory(
        d_model=32,
        d_query=16,
        d_value=16,
        num_heads=1,
        sub_codebook_size=16,
        top_k0=4,
        top_k=2,
    )
    core = LoopedReasoningCore(
        d_model=32,
        num_heads=4,
        num_core_layers=1,
        max_loops=30,
        halt_eps=0.08,
        external_memory=mem,
    ).eval()
    z = torch.randn(1, 28, 32)

    expected_schedules = [
        ([3] * 28, 84, 84, 0, [28] * 3),
        ([30] + [2] * 27, 84, 84, 0, [28, 28] + [1] * 28),
        ([2] * 27 + [30], 84, 840, 756, [28] * 30),
    ]

    for depths, exp_q, exp_total_kv, exp_backfill, exp_lens in expected_schedules:
        v_it = iter(
            8.0 if k == n else -8.0
            for n in depths
            for k in range(1, min(n, 29) + 1)
        )
        qkv_positions: list[int] = []
        kv_backfill_positions: list[int] = []
        h_halt = core.halt_head.register_forward_hook(
            lambda m, a, o: torch.full_like(o, next(v_it))
        )
        h_qkv = core.layers[0].attn.qkv.register_forward_pre_hook(
            lambda m, a: qkv_positions.append(int(a[0].shape[1]))
        )
        orig_proj_kv = core.layers[0].attn.project_kv

        def wrapped_proj_kv(x_bf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            kv_backfill_positions.append(int(x_bf.shape[1]))
            return orig_proj_kv(x_bf)

        core.layers[0].attn.project_kv = wrapped_proj_kv  # type: ignore[method-assign]
        try:
            inc = core.forward_incremental(z)
        finally:
            h_qkv.remove()
            h_halt.remove()
            core.layers[0].attn.project_kv = orig_proj_kv  # type: ignore[method-assign]

        step_it = iter(range(1, 30))
        depth_t = torch.tensor(depths, dtype=torch.long).view(1, 28, 1)
        h_batch = core.halt_head.register_forward_hook(
            lambda m, a, o: torch.where(
                depth_t == next(step_it),
                torch.full_like(o, 8.0),
                torch.full_like(o, -8.0),
            )
        )
        try:
            with torch.no_grad():
                batch = core(z)
        finally:
            h_batch.remove()

        assert inc.memory_query_count == exp_q
        assert inc.q_projected_positions == batch.q_projected_positions == exp_q
        assert sum(qkv_positions) == exp_q
        assert sum(kv_backfill_positions) == exp_backfill
        assert inc.backfill_kv_positions == batch.backfill_kv_positions == exp_backfill
        assert inc.total_kv_cache_positions == batch.total_kv_cache_positions == exp_total_kv
        assert inc.per_step_cache_lengths == batch.per_step_cache_lengths == exp_lens
        assert (inc.latent_out - batch.latent_out).abs().amax().item() < 5e-6

    # Multi-call persistent streaming equivalence with small page_size=8 (exercises paging growth)
    tail_depths = [2] * 27 + [30]
    stream_cache: IncrementalLoopKVCache = core.create_incremental_cache(page_size=8)
    v_stream = iter(
        8.0 if k == n else -8.0
        for n in tail_depths
        for k in range(1, min(n, 29) + 1)
    )
    h_stream = core.halt_head.register_forward_hook(
        lambda m, a, o: torch.full_like(o, next(v_stream))
    )
    try:
        s1 = core.forward_incremental(z[:, :9], cache=stream_cache)
        s2 = core.forward_incremental(z[:, 9:19], cache=stream_cache)
        s3 = core.forward_incremental(z[:, 19:28], cache=stream_cache)
    finally:
        h_stream.remove()

    stream_lat = torch.cat([s1.latent_out, s2.latent_out, s3.latent_out], dim=1)
    assert s3.cache is stream_cache
    assert stream_cache.total_concepts == 28
    assert s3.total_kv_cache_positions == 840
    assert s3.backfill_kv_positions == 756
    assert s3.q_projected_positions == 84
    assert (stream_lat - inc.latent_out).abs().amax().item() < 1e-6

    with pytest.raises(ValueError):
        core.forward_incremental(torch.randn(2, 1, 32), cache=stream_cache)


def test_r3_p3_inference_mode_construction_and_zero_closed_concept_backward() -> None:
    """R3-P3: Model construction inside torch.inference_mode() and zero-closed-concept addressing backward."""
    # 1. Construction and incremental inference entirely inside torch.inference_mode()
    with torch.inference_mode():
        core_inf = LoopedReasoningCore(d_model=64, num_heads=4, num_core_layers=1, max_loops=3).eval()
        z_inf = torch.randn(1, 3, 64)
        out_inf_1 = core_inf.forward_incremental(z_inf)
        out_inf_2 = core_inf.forward_incremental(z_inf)
        assert torch.equal(out_inf_1.latent_out, out_inf_2.latent_out)

        # In-place mutation of inference-tensor parameter must not serve stale cached table
        core_inf.step_mlp[-1].bias.add_(0.5)  # type: ignore[union-attr]
        out_inf_mut = core_inf.forward_incremental(z_inf)
        assert not torch.allclose(out_inf_1.latent_out, out_inf_mut.latent_out)

    # load_state_dict outside inference_mode invalidates _cached_step_mods cleanly
    core_std = LoopedReasoningCore(d_model=64, num_heads=4, num_core_layers=1, max_loops=3).eval()
    z_std = torch.randn(1, 3, 64)
    out_std_1 = core_std.forward_incremental(z_std)
    assert core_std._cached_step_mods is not None
    modified_sd = {k: v.clone() for k, v in core_std.state_dict().items()}
    modified_sd["step_mlp.2.bias"] = modified_sd["step_mlp.2.bias"] + 0.75
    core_std.load_state_dict(modified_sd)
    assert core_std._cached_step_mods is None
    out_std_2 = core_std.forward_incremental(z_std)
    assert not torch.allclose(out_std_1.latent_out, out_std_2.latent_out)

    # 2. Zero closed-concept batch (1-token input) standalone mem_addressing_loss.backward()
    torch.manual_seed(42)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,
        num_heads=4,
        num_core_layers=1,
        max_loops=2,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    m = BeyondMoEModel(cfg).train()
    x_short = torch.tensor([[4], [5]], dtype=torch.long)
    p0 = torch.zeros(2, dtype=torch.long)
    slots = torch.tensor([[27], [19]], dtype=torch.long)

    out_short = m(x_short, target_slots=slots, fact_target_positions=p0)
    assert int(out_short["concept_valid_mask"].sum().item()) == 0
    addr_loss = out_short["mem_addressing_loss"]
    assert addr_loss is not None and addr_loss.requires_grad
    assert addr_loss.item() == 0.0
    addr_loss.backward()
    for p in m.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            assert p.grad.abs().amax().item() == 0.0


def test_r3_p4_seed29_stability_and_held_out_unseen_pairing_hot_swap() -> None:
    """R3-P4: Seed 29 high-LR late-step stability and held-out unseen entity-attribute pairing generalization."""

    def run_hot_swap_trajectory(
        seed: int, lr: float, held_out: bool
    ) -> dict[int, tuple[int, int, int, int]]:
        torch.manual_seed(seed)
        cfg = BeyondMoEConfig(
            vocab_size=32,
            d_local=32,
            d_model=48,
            local_enc_layers=1,
            local_dec_layers=1,
            symbolic_window_size=2,
            min_chunk_len=2,
            max_chunk_len=2,
            num_heads=4,
            num_core_layers=1,
            max_loops=2,
            mem_heads=1,
            mem_d_query=24,
            mem_d_value=32,
            sub_codebook_size=8,
            mem_top_k0=4,
            mem_top_k=2,
        )
        m = BeyondMoEModel(cfg)
        e = torch.arange(4, 8)
        a = torch.arange(20, 24)
        prefix = torch.stack([e, e * 0 + 10, e * 0 + 11, e * 0 + 12], dim=1)
        slots = EntitySlotRegistry(64).lookup(e)
        target_pos = torch.full((4,), 3, dtype=torch.long)
        enc = nn.Embedding(32, 32)
        nn.init.orthogonal_(enc.weight)
        opt = torch.optim.AdamW([*m.parameters(), *enc.parameters()], lr=lr)
        bank = m.external_memory
        forbidden = torch.tensor([2, 3, 0, 1])
        metrics_by_step: dict[int, tuple[int, int, int, int]] = {}

        for step in range(1, 241):
            perm = torch.randperm(4)
            while held_out and bool((perm == forbidden).any().item()):
                perm = torch.randperm(4)
            y = a[perm]
            seq = torch.cat(
                [prefix, y[:, None], torch.zeros(4, 1, dtype=torch.long)], dim=1
            )
            out = m(
                seq,
                slot_overrides=(slots, enc(y)[:, None]),
                target_slots=slots,
                fact_target_positions=target_pos,
                allow_early_exit=False,
            )
            ce = torch.nn.functional.cross_entropy(out["logits"][:, 3], y)
            opt.zero_grad()
            (ce + 0.5 * out["mem_addressing_loss"]).backward()
            opt.step()

            if step % 80 != 0:
                continue
            m.eval()
            with torch.no_grad():
                saved = bank.value_bank.weight.clone()
                base = enc(a)
                bank.hot_swap_slots(slots[:, 0], base)
                res = m(prefix, target_slots=slots, allow_early_exit=False)
                ok = res["logits"][:, 3].argmax(-1) == a
                hits = int(res["mem_natural_hit_mask"].sum().item())
                base_ok = int(ok.sum().item())
                flips = 0
                kept = 0
                for i in range(4):
                    j = (i + 2) % 4
                    bank.hot_swap_slots(slots[:, 0], base)
                    bank.hot_swap_slots(slots[i], base[j : j + 1])
                    pred = m(prefix, allow_early_exit=False)["logits"][:, 3].argmax(-1)
                    flips += int((ok[i] & (pred[i] == a[j])).item())
                    kept += int((ok & (pred == a) & (torch.arange(4) != i)).sum().item())
                metrics_by_step[step] = (hits, base_ok, flips, kept)
                bank.value_bank.weight.copy_(saved)
            m.train()
        return metrics_by_step

    # 1. Seed 29 (previously diverging at step 160/240 under lr=0.015) now converges cleanly
    s29_high_lr = run_hot_swap_trajectory(seed=29, lr=0.015, held_out=False)
    assert s29_high_lr[160] == (4, 4, 4, 12)
    assert s29_high_lr[240] == (4, 4, 4, 12)

    s29_mod_lr = run_hot_swap_trajectory(seed=29, lr=0.0075, held_out=False)
    for st in (80, 160, 240):
        assert s29_mod_lr[st] == (4, 4, 4, 12)

    # 2. Held-out unseen entity-attribute pairings (4->22, 5->23, 6->20, 7->21 never seen in training)
    for held_seed in range(5):
        held_metrics = run_hot_swap_trajectory(seed=held_seed, lr=0.0075, held_out=True)
        for st in (80, 160, 240):
            assert held_metrics[st] == (4, 4, 4, 12)


def test_r4_p1_padding_key_masking_streaming_binding_and_atomic_rollback() -> None:
    """R4-P1: Padding key masking, streaming cache binding, atomic rollback, demand paging, and d_query>=4."""
    import io
    import pytest

    # 0. Degenerate d_query (< 4 or odd) rejection
    for bad_dq in (2, 3, 5):
        with pytest.raises(ValueError):
            ProductKeyExternalMemory(
                d_model=32,
                d_query=bad_dq,
                d_value=24,
                num_heads=1,
                sub_codebook_size=8,
                top_k0=4,
                top_k=2,
            )

    # 1. Mid-sequence padding [1, 1, 0, 1, 1] batch & [3, 2] split streaming suffix invariance,
    #    compact reference equivalence, NaN padding sanitization, and zero padding gradient.
    torch.manual_seed(401)
    mem = ProductKeyExternalMemory(
        d_model=32,
        d_query=16,
        d_value=24,
        num_heads=1,
        sub_codebook_size=8,
        top_k0=4,
        top_k=2,
    )
    core = LoopedReasoningCore(
        d_model=32,
        num_heads=4,
        num_core_layers=1,
        max_loops=3,
        external_memory=mem,
    ).eval()

    valid = torch.tensor([[True, True, False, True, True]])
    valid_idx = [0, 1, 3, 4]
    z_a = torch.randn(1, 5, 32)
    z_b = z_a.clone()
    z_b[:, 2, :] += 125.0

    with torch.no_grad():
        batch_a = core(z_a, valid_mask=valid)
        batch_b = core(z_b, valid_mask=valid)
        compact_ref = core(z_a[:, valid_idx, :])

        cache_a = core.create_incremental_cache(page_size=4)
        s_a1 = core.forward_incremental(z_a[:, :3], cache=cache_a, valid_mask=valid[:, :3])
        s_a2 = core.forward_incremental(z_a[:, 3:], cache=cache_a, valid_mask=valid[:, 3:])
        stream_a = torch.cat([s_a1.latent_out, s_a2.latent_out], dim=1)

        cache_b = core.create_incremental_cache(page_size=4)
        s_b1 = core.forward_incremental(z_b[:, :3], cache=cache_b, valid_mask=valid[:, :3])
        s_b2 = core.forward_incremental(z_b[:, 3:], cache=cache_b, valid_mask=valid[:, 3:])
        stream_b = torch.cat([s_b1.latent_out, s_b2.latent_out], dim=1)

    assert (batch_a.latent_out - batch_b.latent_out).abs().amax().item() == 0.0
    assert (stream_a - stream_b).abs().amax().item() == 0.0
    assert batch_a.latent_out[:, 2, :].abs().amax().item() == 0.0
    assert stream_a[:, 2, :].abs().amax().item() == 0.0
    assert (batch_a.latent_out[:, valid_idx, :] - compact_ref.latent_out).abs().amax().item() < 5e-6
    assert (stream_a[:, valid_idx, :] - compact_ref.latent_out).abs().amax().item() < 5e-6

    core.train()
    z_nan = z_a.clone()
    z_nan[:, 2, :] = float("nan")
    z_nan.requires_grad_(True)
    out_nan = core(z_nan, valid_mask=valid, allow_early_exit=False)
    assert torch.isfinite(out_nan.latent_out).all()
    assert out_nan.latent_out[:, 2, :].abs().amax().item() == 0.0
    out_nan.latent_out[:, valid_idx, :].pow(2).sum().backward()
    assert z_nan.grad is not None and torch.isfinite(z_nan.grad).all()
    assert z_nan.grad[:, 2, :].abs().amax().item() == 0.0
    assert z_nan.grad[:, valid_idx, :].abs().amax().item() > 0.0
    core.eval()

    # 2. torch.save pickle check on BeyondMoEModel and reasoning_core + load_state_dict stale cache rejection
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,
        num_heads=4,
        num_core_layers=1,
        max_loops=4,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    model = BeyondMoEModel(cfg).eval()
    buf_model = io.BytesIO()
    torch.save(model, buf_model)
    buf_model.seek(0)
    reloaded_model = torch.load(buf_model, weights_only=False)
    assert isinstance(reloaded_model, BeyondMoEModel)

    buf_core = io.BytesIO()
    torch.save(model.reasoning_core, buf_core)
    buf_core.seek(0)
    reloaded_core = torch.load(buf_core, weights_only=False)
    assert isinstance(reloaded_core, LoopedReasoningCore)

    z_stream = torch.randn(1, 3, 48)
    bind_cache = model.reasoning_core.create_incremental_cache()
    model.reasoning_core.forward_incremental(z_stream[:, :2], cache=bind_cache)
    model.reasoning_core.load_state_dict(model.reasoning_core.state_dict())
    with pytest.raises(RuntimeError):
        model.reasoning_core.forward_incremental(z_stream[:, 2:], cache=bind_cache)

    bind_cache.reset()
    model.reasoning_core.forward_incremental(z_stream[:, :2], cache=bind_cache)
    model.load_state_dict(model.state_dict())
    with pytest.raises(RuntimeError):
        model.reasoning_core.forward_incremental(z_stream[:, 2:], cache=bind_cache)

    bind_cache.reset()
    s_rec1 = model.reasoning_core.forward_incremental(z_stream[:, :2], cache=bind_cache)
    s_rec2 = model.reasoning_core.forward_incremental(z_stream[:, 2:], cache=bind_cache)
    s_full = model.reasoning_core.forward_incremental(z_stream)
    assert (torch.cat([s_rec1.latent_out, s_rec2.latent_out], dim=1) - s_full.latent_out).abs().amax().item() < 1e-6

    # 3. Autocast & inference_mode mismatch atomic rollback and retry exactness (total_concepts == 3, q == 12)
    h_full_depth = model.reasoning_core.halt_head.register_forward_hook(
        lambda _m, _a, o: torch.full_like(o, -8.0)
    )
    try:
        rb_cache = model.reasoning_core.create_incremental_cache(page_size=4)
        p1 = model.reasoning_core.forward_incremental(z_stream[:, :2], cache=rb_cache)
        assert rb_cache.total_concepts == 2 and rb_cache.q_projected_positions == 8

        # Autocast projected K/V dtype mismatch must reject cleanly without corrupting cache
        with pytest.raises(ValueError):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                model.reasoning_core.forward_incremental(z_stream[:, 2:], cache=rb_cache)
        assert rb_cache.total_concepts == 2 and rb_cache.q_projected_positions == 8

        # Mid-call exception on 2nd appended concept must roll back metadata atomically
        call_counter = {"n": 0}

        def _boom_on_second(_m: nn.Module, _a: object, _o: object) -> None:
            call_counter["n"] += 1
            if call_counter["n"] == 5:
                raise RuntimeError("injected mid-stream failure")

        h_boom = model.reasoning_core.layers[0].attn.o_proj.register_forward_hook(
            _boom_on_second
        )
        try:
            with pytest.raises(RuntimeError, match="injected mid-stream failure"):
                model.reasoning_core.forward_incremental(
                    torch.randn(1, 2, 48), cache=rb_cache
                )
        finally:
            h_boom.remove()
        assert rb_cache.total_concepts == 2 and rb_cache.q_projected_positions == 8

        p2 = model.reasoning_core.forward_incremental(z_stream[:, 2:], cache=rb_cache)
        ref_full = model.reasoning_core.forward_incremental(z_stream)
        assert rb_cache.total_concepts == 3
        assert rb_cache.q_projected_positions == 12
        assert (
            torch.cat([p1.latent_out, p2.latent_out], dim=1) - ref_full.latent_out
        ).abs().amax().item() < 1e-6

        # inference_mode allocation -> outside inference_mode rejection -> inside inference_mode retry exactness
        inf_cache = model.reasoning_core.create_incremental_cache(page_size=4)
        with torch.inference_mode():
            ip1 = model.reasoning_core.forward_incremental(z_stream[:, :2], cache=inf_cache)
        with pytest.raises(RuntimeError):
            model.reasoning_core.forward_incremental(z_stream[:, 2:], cache=inf_cache)
        assert inf_cache.total_concepts == 2 and inf_cache.q_projected_positions == 8
        with torch.inference_mode():
            ip2 = model.reasoning_core.forward_incremental(z_stream[:, 2:], cache=inf_cache)
        assert inf_cache.total_concepts == 3
        assert inf_cache.q_projected_positions == 12
        assert (
            torch.cat([ip1.latent_out, ip2.latent_out], dim=1) - ref_full.latent_out
        ).abs().amax().item() < 1e-6
    finally:
        h_full_depth.remove()

    # 4. Front-heavy demand paging reservation check ([30, 2, ...] <= 96 and 15B meta 4.50 GiB bound)
    core_30 = LoopedReasoningCore(
        d_model=32, num_heads=4, num_core_layers=1, max_loops=30
    ).eval()
    z_front = torch.randn(1, 28, 32)
    front_depths = [30] + [2] * 27
    v_front = iter(
        8.0 if k == n else -8.0
        for n in front_depths
        for k in range(1, min(n, 29) + 1)
    )
    h_front = core_30.halt_head.register_forward_hook(
        lambda _m, _a, o: torch.full_like(o, next(v_front))
    )
    try:
        front_out = core_30.forward_incremental(z_front)
    finally:
        h_front.remove()
    assert front_out.cache is not None
    assert front_out.cache.logical_kv_positions() == 28 + 28 + 28
    assert front_out.cache.allocated_kv_positions() <= 96

    meta_15b_cache = IncrementalLoopKVCache(
        max_loops=30,
        num_core_layers=16,
        num_heads=48,
        head_dim=128,
        d_model=6144,
        page_size=64,
    )
    front_15b_lens = [4096, 4096, 4069] + [1] * 27
    for loop_k, lk in enumerate(front_15b_lens):
        k_meta = torch.empty(1, 48, lk, 128, device="meta", dtype=torch.bfloat16)
        v_meta = torch.empty_like(k_meta)
        for layer_l in range(16):
            meta_15b_cache.append_kv(loop_k, layer_l, k_meta, v_meta, min_capacity=lk)
    expected_4p50_gib = int(4.50 * (1024 ** 3))
    assert meta_15b_cache.logical_kv_bytes() == expected_4p50_gib
    assert meta_15b_cache.allocated_kv_bytes() == expected_4p50_gib


def test_r4_p2_amp_cache_isolation_drop_wrapper_and_cf_branch_modes() -> None:
    """R4-P2: BF16 autocast no-grad cache isolation, keyword-dropping wrapper rejection, and CF branch modes."""
    import pytest

    torch.manual_seed(402)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,
        num_heads=4,
        num_core_layers=1,
        max_loops=2,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    m = BeyondMoEModel(cfg).train()
    trainable_named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    assert len(trainable_named) == 58

    criterion = DMLCCompositeLoss.from_config(cfg)
    reg = EntitySlotRegistry(num_slots=m.external_memory.num_slots, slots_per_entity=1)
    cf = CounterfactualFactPerturber(
        vocab_size=cfg.vocab_size,
        d_value=cfg.mem_d_value,
        entity_slot_registry=reg,
    )

    x_het = torch.tensor(
        [
            [4, 10, 11, 12, 20, 1],
            [5, 10, 11, 12, 21, 1],
            [6, 10, 11, 12, 22, 1],
            [7, 10, 11, 12, 23, 1],
        ],
        dtype=torch.long,
    )
    x_hom = x_het.clone()
    x_hom[:, 4] = 20
    fact_pos = torch.full((4,), 3, dtype=torch.long)
    slots = reg.lookup_from_sequences(x_het)

    # 1. BF16 autocast (cache_enabled=True) no-grad priming before grad backward retains all 53 grads
    for prime_mode in ("eval_hit_rate", "homog_cf", "incremental_no_grad"):
        m.zero_grad(set_to_none=True)
        cf.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
            if prime_mode == "eval_hit_rate":
                info = evaluate_pre_answer_hit_rate(
                    m, x_het, fact_pos, slots, allow_early_exit=False
                )
                assert info["pre_answer_natural_hit_rate"] is not None
            elif prime_mode == "homog_cf":
                cf_hom = cf(
                    m,
                    x_hom,
                    fact_pos,
                    entity_slot_indices=slots,
                    allow_early_exit=False,
                )
                assert cf_hom.valid_pair_count == 0
            else:
                with torch.no_grad():
                    m.eval()
                    _ = m.reasoning_core.forward_incremental(torch.randn(1, 2, 48))
                    m.train()

            out = m(
                x_het,
                target_slots=slots,
                fact_target_positions=fact_pos,
                allow_early_exit=False,
            )
            losses = criterion(x_het, out, predictor=m.world_predictor)
            cf_out = cf(
                m,
                x_het,
                fact_pos,
                entity_slot_indices=slots,
                randomize_derangement=False,
                allow_early_exit=False,
            )
            total = losses["total_loss"] + 0.5 * cf_out.total_cf_loss
        total.backward()

        missing = [n for n, p in trainable_named if p.grad is None]
        assert missing == [], f"Missing grads after {prime_mode}: {missing}"
        assert all(torch.isfinite(p.grad).all() for _, p in trainable_named if p.grad is not None)
        assert m.external_memory.q_proj.weight.grad is not None
        assert m.symbolic_decoder.vocab_head.weight.grad is not None
        assert cf.fact_value_encoder.weight.grad is not None

    # 2. Keyword-dropping wrappers must raise TypeError rather than leaking post-answer tokens
    class _DropCausalKwargs(nn.Module):
        def __init__(self, inner: BeyondMoEModel) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            input_ids: torch.Tensor,
            slot_overrides: object = None,
            target_slots: object = None,
            **_ignored: object,
        ) -> dict[str, object]:
            return self.inner(
                input_ids,
                slot_overrides=slot_overrides,  # type: ignore[arg-type]
                target_slots=target_slots,  # type: ignore[arg-type]
            )

    class _DropEarlyExitOnly(nn.Module):
        def __init__(self, inner: BeyondMoEModel) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            input_ids: torch.Tensor,
            slot_overrides: object = None,
            target_slots: object = None,
            fact_target_positions: object = None,
            **_ignored: object,
        ) -> dict[str, object]:
            return self.inner(
                input_ids,
                slot_overrides=slot_overrides,  # type: ignore[arg-type]
                target_slots=target_slots,  # type: ignore[arg-type]
                fact_target_positions=fact_target_positions,  # type: ignore[arg-type]
            )

    drop_all = _DropCausalKwargs(m)
    drop_early = _DropEarlyExitOnly(m)
    with pytest.raises(TypeError):
        evaluate_pre_answer_hit_rate(drop_all, x_het, fact_pos, slots)
    with pytest.raises(TypeError):
        cf(drop_all, x_het, fact_pos, entity_slot_indices=slots)
    with pytest.raises(TypeError):
        evaluate_pre_answer_hit_rate(
            drop_early, x_het, fact_pos, slots, allow_early_exit=False
        )
    with pytest.raises(TypeError):
        cf(
            drop_early,
            x_het,
            fact_pos,
            entity_slot_indices=slots,
            allow_early_exit=False,
        )

    # 3. BeyondMoEModel hit-rate isolation under slot_overrides and omitted target_slots
    m.eval()
    ov_vals = cf.fact_value_encoder(x_het[:, 4]).unsqueeze(1)
    with torch.no_grad():
        out_ov = m(
            x_het,
            slot_overrides=(slots, ov_vals),
            target_slots=slots,
            fact_target_positions=fact_pos,
            allow_early_exit=False,
        )
        assert out_ov["natural_hit_rate"] is None
        assert out_ov["pre_answer_natural_hit_rate"] is None
        assert out_ov["mem_natural_hit_mask"] is None
        assert out_ov["override_assisted_hit_rate"] is not None
        assert out_ov["override_assisted_hit_mask"] is not None

        out_no_slots = m(
            x_het,
            target_slots=None,
            fact_target_positions=fact_pos,
            allow_early_exit=False,
        )
        assert out_no_slots["natural_hit_rate"] is None
        assert out_no_slots["pre_answer_natural_hit_rate"] is None
        assert out_no_slots["override_assisted_hit_rate"] is None

        # 4. CounterfactualFactPerturber allow_early_exit and 2-branch vs 1-branch addressing modes
        cf_2b_default = cf(
            m,
            x_het,
            fact_pos,
            entity_slot_indices=slots,
            randomize_derangement=False,
            allow_early_exit=False,
        )
        assert cf_2b_default.addressing_branch_count == 2

        cf_2b_from_out = cf(
            m,
            x_het,
            fact_pos,
            entity_slot_indices=slots,
            randomize_derangement=False,
            allow_early_exit=False,
            base_out=out_ov,
        )
        assert cf_2b_from_out.addressing_branch_count == 2
        assert (cf_2b_from_out.total_cf_loss - cf_2b_default.total_cf_loss).abs().item() == 0.0
        assert (
            cf_2b_from_out.addressing_loss is not None
            and cf_2b_default.addressing_loss is not None
            and (cf_2b_from_out.addressing_loss - cf_2b_default.addressing_loss).abs().item() == 0.0
        )

        cf_2b_from_pair = cf(
            m,
            x_het,
            fact_pos,
            entity_slot_indices=slots,
            base_logits=out_ov["logits"],
            base_addressing_loss=out_ov["mem_addressing_loss"],
            randomize_derangement=False,
            allow_early_exit=False,
        )
        assert cf_2b_from_pair.addressing_branch_count == 2
        assert (cf_2b_from_pair.total_cf_loss - cf_2b_default.total_cf_loss).abs().item() == 0.0

        cf_1b_logits_only = cf(
            m,
            x_het,
            fact_pos,
            entity_slot_indices=slots,
            base_logits=out_ov["logits"].detach(),
            randomize_derangement=False,
            allow_early_exit=False,
        )
        assert cf_1b_logits_only.addressing_branch_count == 1
        cf_early = cf(
            m,
            x_het,
            fact_pos,
            entity_slot_indices=slots,
            randomize_derangement=False,
            allow_early_exit=True,
        )
        assert cf_early.addressing_branch_count == 2


def _r4_gloo_ddp_worker(rank: int, world_size: int, port: int) -> None:
    """Module-level 2-rank Gloo DDP worker verifying DMLCJointDDPModule across modes & batches."""
    import os
    import sys
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = BeyondMoEConfig(
            vocab_size=32,
            d_local=32,
            d_model=48,
            local_enc_layers=1,
            local_dec_layers=1,
            symbolic_window_size=2,
            min_chunk_len=2,
            max_chunk_len=2,
            num_heads=4,
            num_core_layers=1,
            max_loops=2,
            mem_heads=1,
            mem_d_query=24,
            mem_d_value=32,
            sub_codebook_size=8,
            mem_top_k0=4,
            mem_top_k=2,
        )
        x_het = torch.tensor(
            [
                [4, 10, 11, 12, 20, 1],
                [5, 10, 11, 12, 21, 1],
            ],
            dtype=torch.long,
        )
        x_hom = torch.tensor(
            [
                [6, 10, 11, 12, 22, 1],
                [7, 10, 11, 12, 22, 1],
            ],
            dtype=torch.long,
        )
        fact_pos = torch.full((2,), 3, dtype=torch.long)

        for mode in ("cf_only", "joint"):
            for find_unused in (False, True):
                torch.manual_seed(1403)
                model = BeyondMoEModel(cfg).train()
                reg = EntitySlotRegistry(
                    num_slots=model.external_memory.num_slots, slots_per_entity=1
                )
                criterion = (
                    DMLCCompositeLoss.from_config(cfg) if mode == "joint" else None
                )
                cf_pert = CounterfactualFactPerturber(
                    vocab_size=cfg.vocab_size,
                    d_value=cfg.mem_d_value,
                    entity_slot_registry=reg,
                )
                joint_mod = DMLCJointDDPModule(
                    model=model,
                    criterion=criterion,
                    cf_perturber=cf_pert,
                    cf_weight=0.5,
                )
                ddp_mod = DDP(joint_mod, find_unused_parameters=find_unused)
                opt = torch.optim.AdamW(ddp_mod.parameters(), lr=1e-3)

                # Iter 0: asymmetric rank batches (rank 0 homogeneous valid_pair_count==0, rank 1 heterogeneous)
                # Iter 1: homogeneous on rank 1 / heterogeneous on both
                batches = [
                    x_hom if rank == 0 else x_het,
                    x_het,
                ]
                for step_idx, xb in enumerate(batches):
                    slots = reg.lookup_from_sequences(xb)
                    opt.zero_grad(set_to_none=True)
                    out = ddp_mod(
                        xb,
                        fact_target_positions=fact_pos,
                        entity_slot_indices=slots,
                        randomize_derangement=False,
                        allow_early_exit=False,
                    )
                    if step_idx == 0 and rank == 0:
                        assert out["valid_pair_count"] == 0
                    else:
                        assert out["valid_pair_count"] == 2
                    out["loss"].backward()
                    for p in joint_mod.parameters():
                        if p.requires_grad:
                            assert p.grad is not None and torch.isfinite(p.grad).all()
                    opt.step()

                # Verify cross-rank parameter synchronization within 1e-6
                for p in joint_mod.parameters():
                    p_max = p.detach().float().clone()
                    p_min = p.detach().float().clone()
                    dist.all_reduce(p_max, op=dist.ReduceOp.MAX)
                    dist.all_reduce(p_min, op=dist.ReduceOp.MIN)
                    assert (p_max - p_min).abs().amax().item() < 1e-6
    finally:
        dist.destroy_process_group()


def test_r4_p3_dataparallel_gather_adapter_and_gloo_2rank_joint_ddp() -> None:
    """R4-P3: DMLCDataParallelAdapter + scatter_gather.gather across uneven chunks and 2-rank Gloo DDP."""
    import socket
    from unittest.mock import patch
    import torch.multiprocessing as mp
    from torch.nn.parallel import scatter_gather

    torch.manual_seed(403)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=6,
        num_heads=4,
        num_core_layers=1,
        max_loops=3,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    m = BeyondMoEModel(cfg).eval()
    reg = EntitySlotRegistry(num_slots=m.external_memory.num_slots, slots_per_entity=1)
    adapter = DMLCDataParallelAdapter(m).eval()

    x0 = torch.tensor([[4, 10, 11, 12, 13, 14, 20, 1], [5, 10, 11, 12, 13, 14, 21, 1]])
    x1 = torch.tensor([[6, 15, 16, 17, 18, 19, 22, 1], [7, 25, 26, 27, 28, 29, 23, 1]])
    fpos = torch.full((2,), 5, dtype=torch.long)
    s0 = reg.lookup_from_sequences(x0)
    s1 = reg.lookup_from_sequences(x1)

    # Force uneven closed chunk counts across replica 0 (max_chunk_len=6 -> 1 chunk)
    # vs replica 1 (min_chunk_len=2 -> 4 chunks) to verify fixed C_cap padding + post-gather trim.
    orig_entropy_head = m.chunker.local_vocab_head.forward

    def _high_boundary_logits(u: torch.Tensor) -> torch.Tensor:
        return torch.zeros(u.size(0), u.size(1), cfg.vocab_size, device=u.device, dtype=u.dtype)

    def _low_boundary_logits(u: torch.Tensor) -> torch.Tensor:
        logits = torch.full(
            (u.size(0), u.size(1), cfg.vocab_size),
            -30.0,
            device=u.device,
            dtype=u.dtype,
        )
        logits[..., 0] = 30.0
        return logits

    try:
        m.chunker.local_vocab_head.forward = _low_boundary_logits  # type: ignore[method-assign]
        raw0 = m(x0, target_slots=s0, fact_target_positions=fpos, allow_early_exit=False)
        rep0 = adapter(x0, target_slots=s0, fact_target_positions=fpos, allow_early_exit=False)

        m.chunker.local_vocab_head.forward = _high_boundary_logits  # type: ignore[method-assign]
        raw1 = m(x1, target_slots=s1, fact_target_positions=fpos, allow_early_exit=False)
        rep1 = adapter(x1, target_slots=s1, fact_target_positions=fpos, allow_early_exit=False)
    finally:
        m.chunker.local_vocab_head.forward = orig_entropy_head  # type: ignore[method-assign]

    assert raw0["concepts"].size(1) != raw1["concepts"].size(1)
    assert rep0["concepts"].size(1) == rep1["concepts"].size(1) == 4

    # Every non-None leaf emitted by DMLCDataParallelAdapter must be a [B_rep, ...] Tensor
    def _assert_tensor_leaves(tree: object) -> None:
        if tree is None:
            return
        if isinstance(tree, torch.Tensor):
            assert tree.dim() >= 1 and tree.size(0) == 2
            return
        if isinstance(tree, dict):
            for val in tree.values():
                _assert_tensor_leaves(val)
            return
        raise AssertionError(f"Non-tensor leaf {type(tree)} in DataParallel adapter output")

    _assert_tensor_leaves(rep0)
    _assert_tensor_leaves(rep1)

    # Exercise PyTorch scatter_gather.gather recursive gather_map directly (patching CUDA-only
    # Gather.apply with torch.cat when running on a CPU-only machine).
    with patch.object(
        scatter_gather.Gather,
        "apply",
        side_effect=lambda _target_dev, dim, *ts: torch.cat(ts, dim=dim),
    ):
        gathered = scatter_gather.gather([rep0, rep1], target_device=-1, dim=0)

    agg_from_gather = aggregate_parallel_outputs(gathered)
    agg_from_seq = aggregate_parallel_outputs([rep0, rep1])
    assert torch.equal(agg_from_gather["logits"], agg_from_seq["logits"])
    assert agg_from_gather["logits"].shape == (4, 8, 32)
    c_expected = max(
        int(raw0["chunk_counts"].max().item()),
        int(raw1["chunk_counts"].max().item()),
        1,
    )
    assert agg_from_gather["concepts"].size(1) == c_expected

    # Exact eligible-sample weighted addressing loss check across replicas
    assert raw0["mem_addressing_loss"] is not None and raw1["mem_addressing_loss"] is not None
    w0 = float((raw0["concept_valid_mask"].bool() & raw0["pre_answer_concept_mask"].bool()).any(dim=1).sum().item())
    w1 = float((raw1["concept_valid_mask"].bool() & raw1["pre_answer_concept_mask"].bool()).any(dim=1).sum().item())
    expected_addr = (w0 * raw0["mem_addressing_loss"] + w1 * raw1["mem_addressing_loss"]) / (w0 + w1)
    assert agg_from_gather["mem_addressing_loss"] is not None
    assert (agg_from_gather["mem_addressing_loss"] - expected_addr).abs().item() < 1e-6

    # 2-rank Gloo mp.spawn DDP integration check
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = int(sock.getsockname()[1])
    mp.spawn(_r4_gloo_ddp_worker, args=(2, free_port), nprocs=2, join=True)


def test_r4_p4_tracked_seeds_19_29_and_held_out_seed_39_regression() -> None:
    """R4-P4: Tracked seen-pairing convergence (seeds 19, 29) and held-out seed 39 stability."""

    def run_tracked_trajectory(
        seed: int, lr: float, held_out: bool
    ) -> tuple[dict[int, tuple[int, int, int, int]], float]:
        torch.manual_seed(seed)
        cfg = BeyondMoEConfig(
            vocab_size=32,
            d_local=32,
            d_model=48,
            local_enc_layers=1,
            local_dec_layers=1,
            symbolic_window_size=2,
            min_chunk_len=2,
            max_chunk_len=2,
            num_heads=4,
            num_core_layers=1,
            max_loops=2,
            mem_heads=1,
            mem_d_query=24,
            mem_d_value=32,
            sub_codebook_size=8,
            mem_top_k0=4,
            mem_top_k=2,
        )
        m = BeyondMoEModel(cfg)
        e = torch.arange(4, 8)
        a = torch.arange(20, 24)
        prefix = torch.stack([e, e * 0 + 10, e * 0 + 11, e * 0 + 12], dim=1)
        slots = EntitySlotRegistry(64).lookup(e)
        target_pos = torch.full((4,), 3, dtype=torch.long)
        enc = nn.Embedding(32, 32)
        nn.init.orthogonal_(enc.weight)
        opt = torch.optim.AdamW([*m.parameters(), *enc.parameters()], lr=lr)
        bank = m.external_memory
        forbidden = torch.tensor([2, 3, 0, 1])
        metrics_by_step: dict[int, tuple[int, int, int, int]] = {}
        peak_raw_rms = 0.0

        def _track_raw_det_rms(_mod: nn.Module, _inp: object, out_delta: torch.Tensor) -> None:
            nonlocal peak_raw_rms
            rms = float(
                out_delta.detach().float().pow(2).mean(dim=-1).sqrt().amax().item()
            )
            if rms > peak_raw_rms:
                peak_raw_rms = rms

        h_rms = m.world_predictor.det_mlp.register_forward_hook(_track_raw_det_rms)
        try:
            for step in range(1, 241):
                perm = torch.randperm(4)
                while held_out and bool((perm == forbidden).any().item()):
                    perm = torch.randperm(4)
                y = a[perm]
                seq = torch.cat(
                    [prefix, y[:, None], torch.zeros(4, 1, dtype=torch.long)], dim=1
                )
                out = m(
                    seq,
                    slot_overrides=(slots, enc(y)[:, None]),
                    target_slots=slots,
                    fact_target_positions=target_pos,
                    allow_early_exit=False,
                )
                ce = torch.nn.functional.cross_entropy(out["logits"][:, 3], y)
                opt.zero_grad()
                (ce + 0.5 * out["mem_addressing_loss"]).backward()
                opt.step()

                if step % 80 != 0:
                    continue
                m.eval()
                with torch.no_grad():
                    saved = bank.value_bank.weight.clone()
                    base = enc(a)
                    bank.hot_swap_slots(slots[:, 0], base)
                    res = m(prefix, target_slots=slots, allow_early_exit=False)
                    ok = res["logits"][:, 3].argmax(-1) == a
                    hits = int(res["mem_natural_hit_mask"].sum().item())
                    base_ok = int(ok.sum().item())
                    flips = 0
                    kept = 0
                    for i in range(4):
                        j = (i + 2) % 4
                        bank.hot_swap_slots(slots[:, 0], base)
                        bank.hot_swap_slots(slots[i], base[j : j + 1])
                        pred = m(prefix, allow_early_exit=False)["logits"][:, 3].argmax(-1)
                        flips += int((ok[i] & (pred[i] == a[j])).item())
                        kept += int((ok & (pred == a) & (torch.arange(4) != i)).sum().item())
                    metrics_by_step[step] = (hits, base_ok, flips, kept)
                    bank.value_bank.weight.copy_(saved)
                m.train()
        finally:
            h_rms.remove()
        return metrics_by_step, peak_raw_rms

    # 1. Seen-pairing convergence on tracked slow-start seeds 19 and 29
    for tracked_seed in (19, 29):
        mod_metrics, mod_rms = run_tracked_trajectory(
            seed=tracked_seed, lr=0.0075, held_out=False
        )
        assert mod_rms < 8.0
        for st in (80, 160, 240):
            assert mod_metrics[st] == (4, 4, 4, 12)

        high_metrics, _ = run_tracked_trajectory(
            seed=tracked_seed, lr=0.015, held_out=False
        )
        assert high_metrics[160] == (4, 4, 4, 12)
        assert high_metrics[240] == (4, 4, 4, 12)

    # 2. Held-out unseen pairing stability on tracked boundary seed 39 (bounded RMS < 8.0)
    s39_metrics, s39_peak_rms = run_tracked_trajectory(
        seed=39, lr=0.0075, held_out=True
    )
    assert s39_peak_rms < 8.0
    for st in (80, 160, 240):
        hits, base_ok, flips, kept = s39_metrics[st]
        assert hits == 4
        assert base_ok == 4
        assert flips >= 3
        assert kept == 12


def test_r5_p1_wrapper_immutability_unwrap_and_cf_branch_validation() -> None:
    """R5-P1/P2: Wrapper immutability, _unwrap_model slot parity, slot bounds, and CF base_out validation."""
    import pytest

    torch.manual_seed(501)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,
        num_heads=4,
        num_core_layers=1,
        max_loops=2,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    m = BeyondMoEModel(cfg).eval()
    x = torch.tensor([[4, 10, 11, 12, 20, 1], [5, 10, 11, 12, 21, 1]], dtype=torch.long)

    # 1. _unwrap_model through DMLCDataParallelAdapter and nn.DataParallel preserves default 64-slot registry
    dp_adapter = DMLCDataParallelAdapter(m).eval()
    dp_wrapped = nn.DataParallel(dp_adapter)
    cf_direct = CounterfactualFactPerturber(cfg.vocab_size, cfg.mem_d_value)
    p_base = torch.full((2,), 3, dtype=torch.long)
    out_direct = cf_direct(
        m, x, p_base, randomize_derangement=False, allow_early_exit=False
    )

    class _AdapterRunner(nn.Module):
        def __init__(self, wrapped: nn.Module) -> None:
            super().__init__()
            self.module = wrapped

        def forward(self, *args: object, **kwargs: object) -> dict[str, object]:
            return aggregate_parallel_outputs(self.module(*args, **kwargs))

    for wrapped_mod in (_AdapterRunner(dp_adapter), _AdapterRunner(dp_wrapped)):
        cf_wrap = CounterfactualFactPerturber(cfg.vocab_size, cfg.mem_d_value)
        cf_wrap.load_state_dict(cf_direct.state_dict())
        out_wrap = cf_wrap(
            wrapped_mod, x, p_base, randomize_derangement=False, allow_early_exit=False
        )
        assert (out_wrap.total_cf_loss - out_direct.total_cf_loss).abs().item() < 1e-6
        slots_d = EntitySlotRegistry(num_slots=m.external_memory.num_slots).lookup_from_sequences(x)
        hit_d = evaluate_pre_answer_hit_rate(
            m, x, p_base, slots_d, allow_early_exit=False
        )
        hit_w = evaluate_pre_answer_hit_rate(
            wrapped_mod, x, p_base, slots_d, allow_early_exit=False
        )
        assert hit_d["pre_answer_natural_hit_rate"] == hit_w["pre_answer_natural_hit_rate"]
        assert torch.equal(hit_d["mem_natural_hit_mask"], hit_w["mem_natural_hit_mask"])

    # 2. Malicious/buggy wrappers (in-place add_(1), use_adaptive_halting=True override, dropped target_slots)
    class _InPlaceMutatePosWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.model = inner

        def forward(self, input_ids: torch.Tensor, **kw: object) -> dict[str, object]:
            pos = kw.get("fact_target_positions")
            if isinstance(pos, torch.Tensor):
                pos.add_(1)
            return self.model(input_ids, **kw)

    class _OverrideAdaptiveHaltingWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.model = inner

        def forward(self, input_ids: torch.Tensor, **kw: object) -> dict[str, object]:
            return self.model(input_ids, **kw, use_adaptive_halting=True)

    class _DropTargetSlotsWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.model = inner

        def forward(self, input_ids: torch.Tensor, **kw: object) -> dict[str, object]:
            kw.pop("target_slots", None)
            return self.model(input_ids, **kw)

    slots = EntitySlotRegistry(num_slots=m.external_memory.num_slots).lookup_from_sequences(x)
    caller_pos = torch.zeros(2, dtype=torch.long)
    for bad_wrapper in (
        _InPlaceMutatePosWrapper(m),
        _OverrideAdaptiveHaltingWrapper(m),
        _DropTargetSlotsWrapper(m),
    ):
        with pytest.raises(TypeError):
            evaluate_pre_answer_hit_rate(
                bad_wrapper, x, caller_pos, slots, allow_early_exit=False
            )
        assert caller_pos.tolist() == [0, 0]
        with pytest.raises(TypeError):
            cf_direct(
                bad_wrapper,
                x,
                caller_pos,
                entity_slot_indices=slots,
                randomize_derangement=False,
                allow_early_exit=False,
            )
        assert caller_pos.tolist() == [0, 0]

    # 3. Out-of-range / non-integer slot validation across memory, short sequences (num_active == 0), and CF
    with pytest.raises(ValueError):
        m.external_memory.hot_swap_slots(
            torch.tensor([64]), torch.randn(1, cfg.mem_d_value)
        )
    with pytest.raises(ValueError):
        m(x[:, :1], target_slots=torch.tensor([[64], [0]]))
    with pytest.raises(ValueError):
        m(
            x,
            slot_overrides=(
                torch.tensor([[-1], [0]]),
                torch.randn(2, 1, cfg.mem_d_value),
            ),
        )
    with pytest.raises(ValueError):
        evaluate_pre_answer_hit_rate(
            m, x, p_base, torch.tensor([[64], [0]]), allow_early_exit=False
        )
    with pytest.raises(ValueError):
        cf_direct(
            m,
            x,
            p_base,
            entity_slot_indices=torch.tensor([[64], [0]]),
            randomize_derangement=False,
        )

    # 4. Incomplete base_out rejected; grad_addressing_branch_count distinguishes live vs detached base branch
    m.train()
    bad_base_out = m(x, fact_target_positions=p_base, allow_early_exit=False)
    with pytest.raises((TypeError, ValueError)):
        cf_direct(
            m,
            x,
            p_base,
            entity_slot_indices=slots,
            base_logits=bad_base_out["logits"],
            base_out=bad_base_out,
            randomize_derangement=False,
            allow_early_exit=False,
        )

    good_base_out = m(
        x,
        target_slots=slots,
        fact_target_positions=p_base,
        allow_early_exit=False,
    )
    stripped_addr_out = dict(good_base_out)
    stripped_addr_out["mem_addressing_loss"] = None
    stripped_addr_out["parallel_metrics"] = None
    with pytest.raises(ValueError):
        cf_direct(
            m,
            x,
            p_base,
            entity_slot_indices=slots,
            base_logits=good_base_out["logits"],
            base_out=stripped_addr_out,
            randomize_derangement=False,
            allow_early_exit=False,
        )
    cf_two_live = cf_direct(
        m,
        x,
        p_base,
        entity_slot_indices=slots,
        base_logits=good_base_out["logits"],
        base_out=good_base_out,
        randomize_derangement=False,
        allow_early_exit=False,
    )
    assert cf_two_live.addressing_branch_count == 2
    assert cf_two_live.grad_addressing_branch_count == 2

    assert good_base_out["mem_addressing_loss"] is not None
    cf_detached_base = cf_direct(
        m,
        x,
        p_base,
        entity_slot_indices=slots,
        base_logits=good_base_out["logits"].detach(),
        base_addressing_loss=good_base_out["mem_addressing_loss"].detach(),
        randomize_derangement=False,
        allow_early_exit=False,
    )
    assert cf_detached_base.addressing_branch_count == 2
    assert cf_detached_base.grad_addressing_branch_count == 1

    cf_single = cf_direct(
        m,
        x,
        p_base,
        entity_slot_indices=slots,
        base_logits=good_base_out["logits"].detach(),
        randomize_derangement=False,
        allow_early_exit=False,
    )
    assert cf_single.addressing_branch_count == 1
    assert cf_single.grad_addressing_branch_count == 1


def test_r5_p2_dataparallel_exact_single_machine_equivalence_natural_unequal() -> None:
    """R5-P1-3/P2-1/P2-3/P3: Exact single-machine parity for DMLCDataParallelAdapter on natural unequal chunks."""
    from unittest.mock import patch
    from torch.nn.parallel import scatter_gather

    torch.manual_seed(42)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,
        num_heads=4,
        num_core_layers=1,
        max_loops=2,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    m = BeyondMoEModel(cfg).eval()
    m.cfg.max_chunk_len = m.chunker.max_chunk_len = 4
    with torch.no_grad():
        m.reasoning_core.halt_head.bias.fill_(2.4)
        m.reasoning_core.halt_head.weight.mul_(6.0)
        m.chunker.boundary_proj.bias.fill_(-0.6)
    adapter = DMLCDataParallelAdapter(m).eval()

    # Two fixed natural unequal-chunk inputs (no monkeypatching of local_vocab_head) + short edge cases
    y_unequal_0 = torch.tensor(
        [
            [13, 28, 18, 14, 3, 30, 3, 26, 17],
            [26, 17, 7, 1, 15, 30, 13, 25, 31],
            [22, 0, 16, 9, 31, 31, 15, 2, 18],
        ],
        dtype=torch.long,
    )
    y_unequal_14 = torch.tensor(
        [
            [22, 30, 2, 12, 6, 0, 17, 20, 15],
            [10, 28, 24, 16, 4, 5, 13, 13, 18],
            [4, 17, 10, 23, 11, 18, 20, 28, 27],
        ],
        dtype=torch.long,
    )
    y_tail_5 = torch.tensor(
        [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]], dtype=torch.long
    )
    y_short_1 = torch.tensor([[3], [7]], dtype=torch.long)

    cases = [
        (y_unequal_0, torch.full((3,), 7, dtype=torch.long), torch.tensor([[3], [4], [5]]), True, [3, 2, 2]),
        (y_unequal_14, torch.full((3,), 7, dtype=torch.long), torch.tensor([[3], [4], [5]]), True, [2, 2, 3]),
        (y_tail_5, torch.full((3,), 3, dtype=torch.long), torch.tensor([[3], [4], [5]]), False, None),
        (y_short_1, torch.zeros(2, dtype=torch.long), torch.tensor([[1], [2]]), False, [0, 0]),
    ]

    for xb, fpos, tslots, early_exit, expected_chunks in cases:
        ref = m(
            xb,
            target_slots=tslots,
            fact_target_positions=fpos,
            allow_early_exit=early_exit,
        )
        outs = [
            adapter(
                xb[sl],
                target_slots=tslots[sl],
                fact_target_positions=fpos[sl],
                allow_early_exit=early_exit,
            )
            for sl in (slice(0, 1), slice(1, None))
        ]
        with patch.object(
            scatter_gather.Gather,
            "apply",
            side_effect=lambda _dev, dim, *ts: torch.cat(ts, dim=dim),
        ):
            g = aggregate_parallel_outputs(
                scatter_gather.gather(outs, target_device=-1, dim=0)
            )

        assert set(ref.keys()) == set(g.keys())
        if expected_chunks is not None:
            assert ref["chunk_counts"].tolist() == expected_chunks
        assert torch.equal(ref["chunk_counts"], g["chunk_counts"])
        assert (g["logits"] - ref["logits"]).abs().amax().item() < 1e-6

        # Batch forwards allocate zero IncrementalLoopKVCache positions/bytes
        assert ref["allocated_kv_positions"] == 0 and ref["allocated_kv_bytes"] == 0
        assert g["allocated_kv_positions"] == 0 and g["allocated_kv_bytes"] == 0

        for metric_key in (
            "compression_ratio",
            "effective_compression_ratio",
            "closed_chunk_mean_len",
            "mean_tail_len",
        ):
            assert abs(float(g[metric_key]) - float(ref[metric_key])) < 1e-6

        for exact_key in (
            "per_step_active_counts",
            "per_step_cache_lengths",
            "total_kv_cache_positions",
            "logical_kv_bytes",
            "q_projected_positions",
            "backfill_kv_positions",
            "active_concept_steps",
            "memory_query_count",
        ):
            assert g[exact_key] == ref[exact_key], f"Mismatch on {exact_key}: {g[exact_key]} vs {ref[exact_key]}"

        # Physical QKV sample positions sum actual per-replica hardware work across sub-batches
        expected_phys_samples = int(
            round(
                sum(
                    float(rep["q_projected_sample_positions"].sum().item())
                    for rep in outs
                )
            )
        )
        assert g["q_projected_sample_positions"] == expected_phys_samples
        assert g["call_q_projected_sample_positions"] == expected_phys_samples

        # Exact global loss and q_proj gradient parity
        assert (g["mem_balance_loss"] - ref["mem_balance_loss"]).abs().item() < 1e-6
        if int(ref["chunk_counts"].sum().item()) > 0:
            gb_ref = torch.autograd.grad(
                ref["mem_balance_loss"], m.external_memory.q_proj.weight, retain_graph=True
            )[0]
            gb_agg = torch.autograd.grad(
                g["mem_balance_loss"], m.external_memory.q_proj.weight, retain_graph=True
            )[0]
            assert (gb_agg - gb_ref).abs().amax().item() < 1e-5

        if ref["mem_addressing_loss"] is None:
            assert g["mem_addressing_loss"] is None
        else:
            assert g["mem_addressing_loss"] is not None
            assert (g["mem_addressing_loss"] - ref["mem_addressing_loss"]).abs().item() < 1e-5
            if ref["mem_addressing_loss"].requires_grad and int(ref["chunk_counts"].sum().item()) > 0:
                ga_ref = torch.autograd.grad(
                    ref["mem_addressing_loss"],
                    m.external_memory.q_proj.weight,
                    retain_graph=True,
                )[0]
                ga_agg = torch.autograd.grad(
                    g["mem_addressing_loss"],
                    m.external_memory.q_proj.weight,
                    retain_graph=True,
                )[0]
                assert (ga_agg - ga_ref).abs().amax().item() < 1e-5


def _r5_sparse_gloo_ddp_worker(rank: int, world_size: int, port: int) -> None:
    """Module-level 2-rank Gloo DDP worker verifying mem_sparse=True across modes + single-machine parity."""
    import os
    import sys
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = BeyondMoEConfig(
            vocab_size=32,
            d_local=32,
            d_model=48,
            local_enc_layers=1,
            local_dec_layers=1,
            symbolic_window_size=2,
            min_chunk_len=2,
            max_chunk_len=2,
            num_heads=4,
            num_core_layers=1,
            max_loops=2,
            mem_heads=1,
            mem_d_query=24,
            mem_d_value=32,
            sub_codebook_size=8,
            mem_top_k0=4,
            mem_top_k=2,
            mem_sparse=True,
        )
        x_hom = torch.tensor(
            [[6, 10, 11, 12, 22, 1], [7, 10, 11, 12, 22, 1]], dtype=torch.long
        )
        x_het = torch.tensor(
            [[4, 10, 11, 12, 20, 1], [5, 10, 11, 12, 21, 1]], dtype=torch.long
        )
        fact_pos = torch.full((2,), 3, dtype=torch.long)

        def _build_joint(mode: str) -> tuple[DMLCJointDDPModule, EntitySlotRegistry]:
            torch.manual_seed(1503)
            mod = BeyondMoEModel(cfg).train()
            reg = EntitySlotRegistry(
                num_slots=mod.external_memory.num_slots, slots_per_entity=1
            )
            crit = (
                DMLCCompositeLoss.from_config(cfg)
                if mode in ("main", "joint")
                else None
            )
            cf = (
                CounterfactualFactPerturber(
                    vocab_size=cfg.vocab_size,
                    d_value=cfg.mem_d_value,
                    entity_slot_registry=reg,
                )
                if mode in ("joint", "cf_only")
                else None
            )
            return DMLCJointDDPModule(mod, criterion=crit, cf_perturber=cf, cf_weight=0.5), reg

        for mode in ("main", "joint", "cf_only"):
            for find_unused in (False, True):
                joint_mod, reg = _build_joint(mode)
                joint_ref, _ = _build_joint(mode)
                ddp_mod = DDP(joint_mod, find_unused_parameters=find_unused)

                xb = x_hom if rank == 0 else x_het
                slots = reg.lookup_from_sequences(xb)
                torch.manual_seed(2000 + rank)
                out = ddp_mod(
                    xb,
                    fact_target_positions=fact_pos,
                    entity_slot_indices=slots,
                    randomize_derangement=False,
                    allow_early_exit=False,
                )
                if mode in ("joint", "cf_only") and rank == 0:
                    assert out["valid_pair_count"] == 0
                out["loss"].backward()

                # Single-machine reference objective: 0.5 * (L(rank0) + L(rank1))
                torch.manual_seed(2000 + 0)
                out_r0 = joint_ref(
                    x_hom,
                    fact_target_positions=fact_pos,
                    entity_slot_indices=reg.lookup_from_sequences(x_hom),
                    randomize_derangement=False,
                    allow_early_exit=False,
                )
                torch.manual_seed(2000 + 1)
                out_r1 = joint_ref(
                    x_het,
                    fact_target_positions=fact_pos,
                    entity_slot_indices=reg.lookup_from_sequences(x_het),
                    randomize_derangement=False,
                    allow_early_exit=False,
                )
                (0.5 * (out_r0["loss"] + out_r1["loss"])).backward()

                for (name, p_ddp), (_, p_ref) in zip(
                    joint_mod.named_parameters(), joint_ref.named_parameters()
                ):
                    if not p_ddp.requires_grad:
                        assert p_ddp.grad is None and p_ref.grad is None
                        continue
                    assert p_ddp.grad is not None and p_ref.grad is not None, f"Missing grad on {name}"
                    g_ddp = (
                        p_ddp.grad.coalesce().to_dense().float()
                        if p_ddp.grad.is_sparse
                        else p_ddp.grad.detach().float()
                    )
                    g_ref = (
                        p_ref.grad.coalesce().to_dense().float()
                        if p_ref.grad.is_sparse
                        else p_ref.grad.detach().float()
                    )
                    assert torch.isfinite(g_ddp).all()
                    # 1) Cross-rank gradient synchronization
                    g_max = g_ddp.clone()
                    g_min = g_ddp.clone()
                    dist.all_reduce(g_max, op=dist.ReduceOp.MAX)
                    dist.all_reduce(g_min, op=dist.ReduceOp.MIN)
                    assert (g_max - g_min).abs().amax().item() < 1e-6, f"Rank mismatch on {name}"
                    # 2) Single-machine reference gradient equivalence
                    assert (g_ddp - g_ref).abs().amax().item() < 1e-5, f"Single-machine diff on {name}"

                # Verify sparse value bank + dense optimizer step succeed cleanly
                dense_params = [
                    p
                    for n, p in ddp_mod.named_parameters()
                    if not n.endswith("value_bank.weight")
                ]
                opt = torch.optim.AdamW(dense_params, lr=1e-3)
                opt.step()
                joint_mod.model.external_memory.step_sparse_value_bank(lr=1e-2)
    finally:
        dist.destroy_process_group()


def test_r5_p3_sparse_gloo_ddp_and_single_machine_grad_equivalence() -> None:
    """R5-P1-4/P3: 2-rank Gloo DDP with mem_sparse=True across main/joint/cf_only + single-machine parity."""
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = int(sock.getsockname()[1])
    mp.spawn(_r5_sparse_gloo_ddp_worker, args=(2, free_port), nprocs=2, join=True)


def test_r5_p4_amp_plain_nograd_priming_transactional_streaming_and_page_cap() -> None:
    """R5-P1-5..P1-9/P2-4: AMP plain no-grad priming, transactional streaming, right-pad BF16, and 45 GiB cap."""
    import pytest
    from unittest.mock import patch
    from dmlc.recurrent_core import CausalConceptSelfAttention

    _has_internal_or_left_padding = (
        CausalConceptSelfAttention._has_internal_or_left_padding
    )

    torch.manual_seed(504)
    cfg = BeyondMoEConfig(
        vocab_size=32,
        d_local=32,
        d_model=48,
        local_enc_layers=1,
        local_dec_layers=1,
        symbolic_window_size=2,
        min_chunk_len=2,
        max_chunk_len=2,
        num_heads=4,
        num_core_layers=1,
        max_loops=4,
        mem_heads=1,
        mem_d_query=24,
        mem_d_value=32,
        sub_codebook_size=8,
        mem_top_k0=4,
        mem_top_k=2,
    )
    m = BeyondMoEModel(cfg).train()
    crit = DMLCCompositeLoss.from_config(cfg)
    x = torch.tensor([[4, 10, 11, 12, 20, 1], [5, 10, 11, 12, 21, 1]], dtype=torch.long)
    slots = EntitySlotRegistry(num_slots=m.external_memory.num_slots).lookup_from_sequences(x)
    fpos = torch.full((2,), 3, dtype=torch.long)

    # 1. Plain no_grad batch priming of BeyondMoEModel and LoopedReasoningCore inside outer BF16 AMP scope
    total_trainable = sum(1 for p in m.parameters() if p.requires_grad)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        with torch.no_grad():
            _ = m(x, target_slots=slots, fact_target_positions=fpos)
            _ = m.reasoning_core(torch.randn(2, 3, cfg.d_model))
        m.zero_grad(set_to_none=True)
        out_amp = m(x, target_slots=slots, fact_target_positions=fpos)
        losses_amp = crit(x, out_amp, predictor=m.world_predictor)
        loss_amp = losses_amp["total_loss"] + out_amp["mem_addressing_loss"]
    loss_amp.backward()
    grads_present = sum(
        1 for p in m.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
    )
    assert grads_present == total_trainable and total_trainable >= 53

    # 2. Empty slice under inference_mode, transactional rollback (cross-mode resize + torch.cat failure),
    #    and inference_mode hot_swap_slots cache invalidation
    m.eval()
    core = m.reasoning_core
    z_seq = torch.randn(2, 4, cfg.d_model)
    with torch.inference_mode():
        first_inc = core.forward_incremental(z_seq[:, :1])
        cache = first_inc.cache
        assert cache is not None and cache.total_concepts == 1
        empty_out = core.forward_incremental(z_seq[:, :0], cache=cache)
        assert empty_out.latent_out.shape == (2, 0, cfg.d_model)
        assert cache.total_concepts == 1

    with torch.no_grad():
        with pytest.raises(RuntimeError):
            core.forward_incremental(z_seq[:, 1:2], cache=cache)
    assert cache.total_concepts == 1

    orig_cat = torch.cat

    def _fail_final_cat(tensors: object, dim: int = 0, *args: object, **kwargs: object) -> torch.Tensor:
        if (
            isinstance(tensors, list)
            and len(tensors) == 2
            and dim == 1
            and isinstance(tensors[0], torch.Tensor)
            and tensors[0].shape == (2, 1, cfg.d_model)
        ):
            raise RuntimeError("Injected final torch.cat failure")
        return orig_cat(tensors, dim=dim, *args, **kwargs)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError):
        with torch.inference_mode(), patch("torch.cat", side_effect=_fail_final_cat):
            core.forward_incremental(z_seq[:, 1:3], cache=cache)
    assert cache.total_concepts == 1

    with torch.inference_mode():
        rest_retry = core.forward_incremental(z_seq[:, 1:], cache=cache)
        fresh_all = core.forward_incremental(z_seq)
    assert (rest_retry.latent_out - fresh_all.latent_out[:, 1:]).abs().amax().item() == 0.0

    # inference_mode tensor passed to hot_swap_slots invalidates live streaming cache
    with torch.inference_mode():
        inf_val = torch.randn(1, cfg.mem_d_value)
    m.external_memory.hot_swap_slots(torch.tensor([0]), inf_val)
    with pytest.raises(RuntimeError):
        with torch.inference_mode():
            core.forward_incremental(z_seq[:, :1], cache=cache)
    cache.reset()
    with torch.no_grad():
        _ = core.forward_incremental(z_seq[:, :1], cache=cache)
    assert cache.total_concepts == 1

    # 3. Right-padding fast path (_has_internal_or_left_padding == False) & BF16 batch/streaming parity
    assert not _has_internal_or_left_padding(torch.tensor([[True, True, True], [True, True, False]]))
    assert not _has_internal_or_left_padding(torch.zeros(2, 3, dtype=torch.bool))
    assert _has_internal_or_left_padding(torch.tensor([[False, True, True], [True, True, True]]))
    assert _has_internal_or_left_padding(torch.tensor([[True, False, True], [True, True, True]]))

    right_mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    z5 = torch.randn(2, 5, cfg.d_model)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        b_amp = core(z5, valid_mask=right_mask)
        c0_amp = core(z5[:1, :3])
        inc_amp = core.forward_incremental(z5, valid_mask=right_mask)
    assert (b_amp.latent_out[:1, :3] - c0_amp.latent_out).abs().amax().item() == 0.0
    assert (b_amp.latent_out - inc_amp.latent_out).abs().amax().item() < 1e-6
    assert b_amp.memory_query_count == inc_amp.memory_query_count

    # 4. Page-bounded 15B meta K/V capacity across single & double late 30-loop bursts (45.00 GiB exact)
    expected_45_gib = int(45.00 * (1024 ** 3))
    expected_4p50_gib = int(4.50 * (1024 ** 3))
    for schedule, expected_logical, max_reserved_cols in (
        ([(2, 27), (3, 4068), (30, 1)], 122880, 122880),
        ([(2, 54), (3, 4040), (30, 2)], 122880, 122880),
        ([(30, 1), (3, 4068), (2, 27)], 12288, 12315),
    ):
        kv_1layer = IncrementalLoopKVCache(
            max_loops=30,
            num_core_layers=1,
            num_heads=48,
            head_dim=128,
            d_model=6144,
            page_size=64,
        )
        one = torch.empty(1, 48, 1, 128, device="meta", dtype=torch.bfloat16)
        pos = 0
        for depth, count in schedule:
            for _ in range(count):
                pos += 1
                for k_idx in range(depth):
                    need = pos - kv_1layer.filled_len(k_idx, 0)
                    blk = one if need == 1 else torch.empty(
                        1, 48, need, 128, device="meta", dtype=torch.bfloat16
                    )
                    kv_1layer.append_kv(k_idx, 0, blk, blk)
        assert kv_1layer.logical_kv_positions() == expected_logical
        assert kv_1layer.allocated_kv_positions() <= max_reserved_cols
        if expected_logical == 122880:
            assert kv_1layer.allocated_kv_bytes() * 16 == expected_45_gib
        else:
            assert kv_1layer.logical_kv_bytes() * 16 == expected_4p50_gib
            assert kv_1layer.allocated_kv_bytes() * 16 < int(4.51 * (1024 ** 3))
