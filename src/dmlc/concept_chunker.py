"""Pillar C: Entropy-Guided Dynamic Concept Chunking, JEPA/CFM World Predictor,
and Fine-Grained Symbolic Residual Skip Decoder.

Guarantees strict zero future-token leakage via causal chunk-closure counting:
m(t) = sum_{tau <= t} b_tau, binding token step t to predicted concept Z_hat_{m(t)+1}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import _cap_rms_last_dim, _guard_no_grad_autocast_cache
from .recurrent_core import RMSNorm, SwiGLUFFN


class CausalConvBlock(nn.Module):
    """Strictly causal 1D depthwise-separable convolution block (left-padded only)."""

    def __init__(self, d_local: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.norm = RMSNorm(d_local)
        self.dw_conv = nn.Conv1d(
            d_local, d_local, kernel_size=kernel_size, padding=0, groups=d_local
        )
        self.pw_proj = nn.Linear(d_local, d_local, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_local]
        h = self.norm(x).transpose(1, 2)  # [B, d_local, T]
        h = F.pad(h, (self.kernel_size - 1, 0))  # strict left padding only
        h = F.silu(self.dw_conv(h)).transpose(1, 2)
        return x + self.pw_proj(h)


class CausalLocalEncoder(nn.Module):
    """Lightweight token/byte causal encoder producing fine-grained symbolic features u_{1:T}."""

    def __init__(
        self,
        vocab_size: int,
        d_local: int = 128,
        num_layers: int = 2,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_local = d_local
        self.tok_emb = nn.Embedding(vocab_size, d_local)
        self.blocks = nn.ModuleList(
            [CausalConvBlock(d_local, kernel_size=kernel_size) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(d_local)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        with _guard_no_grad_autocast_cache():
            h = self.tok_emb(input_ids)
            for blk in self.blocks:
                h = blk(h)
            return self.norm(h)


def compute_concept_end_positions(b_hard: torch.Tensor) -> torch.Tensor:
    """Return 0-indexed closure token positions [B, C_max] for all closed concepts (-1 if padded).

    Because local encoding and dynamic boundary detection are strictly causal, concept (b, c)
    exists in prefix input_ids[b, :t_ans + 1] iff valid_mask[b, c] and 0 <= end_pos[b, c] <= t_ans.
    """
    bsz, seq_t = b_hard.shape
    device = b_hard.device
    b_bool = b_hard > 0.5
    b_long = b_bool.long()
    chunk_counts = b_long.sum(dim=1)  # [B]
    c_max = int(chunk_counts.max().item()) if (bsz > 0 and seq_t > 0) else 0
    if seq_t == 0 or c_max == 0:
        return torch.full((bsz, 1), -1, device=device, dtype=torch.long)

    tok_chunk_id = torch.cumsum(b_long, dim=1) - b_long  # [B, T], equals c at closure token e_c
    sink_id = torch.full_like(tok_chunk_id, c_max)
    end_slot = torch.where(b_bool, tok_chunk_id, sink_id)
    t_indices = (
        torch.arange(seq_t, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(bsz, seq_t)
    )
    end_buf = torch.zeros(bsz, c_max + 1, device=device, dtype=torch.long)
    end_buf.scatter_add_(
        1, end_slot, torch.where(b_bool, t_indices, torch.zeros_like(t_indices))
    )
    valid_mask = torch.arange(c_max, device=device).unsqueeze(0) < chunk_counts.unsqueeze(1)
    return torch.where(
        valid_mask,
        end_buf[:, :c_max],
        torch.full((bsz, c_max), -1, device=device, dtype=torch.long),
    )


def build_pre_answer_concept_mask(
    concept_end_positions: torch.Tensor,
    concept_valid_mask: torch.Tensor,
    fact_target_positions: torch.Tensor,
) -> torch.Tensor:
    """Build exact boolean mask of concepts causally closed at or before fact_target_positions.

    Args:
        concept_end_positions: [B, C_max] 0-indexed token positions where each concept closed.
        concept_valid_mask: [B, C_max] boolean validity mask for closed concepts.
        fact_target_positions: [B] or [B, S_ov] 0-indexed token positions t_ans right before
            the target answer token at t_ans + 1 (corresponding to prefix input_ids[:, :t_ans + 1]).
    Returns:
        Boolean mask of shape [B, C_max] (if fact_target_positions is 1D) or [B, C_max, S_ov]
        (if fact_target_positions is 2D).
    """
    base_valid = concept_valid_mask.bool() & (concept_end_positions >= 0)
    if fact_target_positions.dim() == 1:
        return base_valid & (
            concept_end_positions <= fact_target_positions.to(torch.long).unsqueeze(1)
        )
    if fact_target_positions.dim() == 2:
        return base_valid.unsqueeze(-1) & (
            concept_end_positions.unsqueeze(-1)
            <= fact_target_positions.to(torch.long).unsqueeze(1)
        )
    raise ValueError(
        f"fact_target_positions must be 1D [B] or 2D [B, S_ov], got shape {tuple(fact_target_positions.shape)}"
    )


class ConceptSpanPooler(nn.Module):
    """Pools variable-length closed token spans [s_c, e_c] into d_model concept vectors.

    Extracted as a standalone module so an identical EMA copy can produce stop-gradient
    JEPA / Flow-Matching target concepts without representation collapse.
    """

    def __init__(self, d_local: int, d_model: int) -> None:
        super().__init__()
        self.d_local = d_local
        self.d_model = d_model
        self.pool_score = nn.Linear(d_local, 1)
        self.up_proj = nn.Linear(d_local, d_model, bias=False)
        self.end_proj = nn.Linear(d_local, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(
        self,
        u: torch.Tensor,
        b_hard: torch.Tensor,
        b_st: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool completed spans strictly from tokens within each closed chunk in O(B * T * d).

        Uses segment-ID scatter reductions instead of dense [B, C_max, T] masks so peak
        memory scales linearly with sequence length T.

        Args:
            u: [B, T, d_local] causal local features.
            b_hard: [B, T] binary float tensor (1.0 where token t closes a chunk).
            b_st: Optional [B, T] straight-through boundary tensor (1.0 forward, grad to pi_t).
        Returns:
            concepts: [B, C_max, d_model] pooled concept vectors.
            valid_mask: [B, C_max] boolean mask for valid chunks per sample.
            chunk_counts: [B] integer count of closed chunks per sample.
        """
        with _guard_no_grad_autocast_cache():
            return self._forward_pooler_impl(u=u, b_hard=b_hard, b_st=b_st)

    def _forward_pooler_impl(
        self,
        u: torch.Tensor,
        b_hard: torch.Tensor,
        b_st: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_t, _ = u.shape
        device = u.device
        dtype = u.dtype

        if b_st is None:
            b_st = b_hard

        b_bool = b_hard > 0.5
        chunk_counts = b_bool.long().sum(dim=1)  # [B]
        c_max = int(chunk_counts.max().item()) if (bsz > 0 and seq_t > 0) else 0

        if seq_t == 0 or c_max == 0:
            zero_grad_anchor = (
                u.float().sum() * 0.0
                + self.pool_score.weight.reshape(-1)[0].float() * 0.0
                + self.up_proj.weight.reshape(-1)[0].float() * 0.0
            ).to(dtype=dtype)
            empty_z = (
                torch.zeros(bsz, 1, self.d_model, device=device, dtype=dtype)
                + zero_grad_anchor
            )
            empty_mask = torch.zeros(bsz, 1, device=device, dtype=torch.bool)
            return empty_z, empty_mask, chunk_counts

        # Token t belongs to 0-indexed chunk_id = cumsum(b_hard) - b_hard.
        # Unclosed trailing tokens have tok_chunk_id == chunk_counts[b], routed to sink c_max.
        b_long = b_bool.long()
        tok_chunk_id = torch.cumsum(b_long, dim=1) - b_long  # [B, T]
        tok_in_closed = tok_chunk_id < chunk_counts.unsqueeze(1)  # [B, T]
        sink_id = torch.full_like(tok_chunk_id, c_max)
        safe_chunk_id = torch.where(tok_in_closed, tok_chunk_id, sink_id)  # [B, T] in 0..c_max

        # Numerically stable O(B * T) segment softmax in float32 (AMP/BF16 safe)
        raw_scores = self.pool_score(u).squeeze(-1).float()  # [B, T] fp32
        with torch.no_grad():
            seg_max = torch.full(
                (bsz, c_max + 1), float("-inf"), device=device, dtype=torch.float32
            )
            masked_det = torch.where(
                tok_in_closed,
                raw_scores.detach(),
                torch.full_like(raw_scores, float("-inf")),
            )
            seg_max.scatter_reduce_(
                1, safe_chunk_id, masked_det, reduce="amax", include_self=True
            )
            seg_max = torch.where(
                torch.isfinite(seg_max), seg_max, torch.zeros_like(seg_max)
            )

        tok_max = torch.gather(seg_max, 1, safe_chunk_id)  # [B, T] fp32
        closed_f32 = tok_in_closed.to(torch.float32)
        exp_scores = torch.exp(raw_scores - tok_max) * closed_f32  # [B, T] fp32
        seg_sum = torch.zeros(
            bsz, c_max + 1, device=device, dtype=torch.float32
        ).scatter_add(1, safe_chunk_id, exp_scores)
        tok_denom = torch.gather(seg_sum, 1, safe_chunk_id).clamp_min(1e-12)
        tok_weights = exp_scores / tok_denom  # [B, T] fp32, exact 0.0 outside closed chunks

        u_f32 = u.float()
        idx_d = safe_chunk_id.unsqueeze(-1).expand(-1, -1, self.d_local)
        weighted_u = u_f32 * tok_weights.unsqueeze(-1)
        pooled_local = (
            torch.zeros(
                bsz, c_max + 1, self.d_local, device=device, dtype=torch.float32
            )
            .scatter_add(1, idx_d, weighted_u)[:, :c_max, :]
            .to(dtype)
        )

        is_closed_end = b_bool & tok_in_closed
        end_f32 = is_closed_end.to(torch.float32)
        end_u = u_f32 * end_f32.unsqueeze(-1)
        end_local = (
            torch.zeros(
                bsz, c_max + 1, self.d_local, device=device, dtype=torch.float32
            )
            .scatter_add(1, idx_d, end_u)[:, :c_max, :]
            .to(dtype)
        )

        # Straight-through boundary multiplier: forward value is 1.0 on valid chunks,
        # backward passes gradient directly to boundary probability pi_{e_c}.
        end_st = b_st.float() * end_f32
        st_mult = (
            torch.zeros(bsz, c_max + 1, device=device, dtype=torch.float32)
            .scatter_add(1, safe_chunk_id, end_st)[:, :c_max]
            .unsqueeze(-1)
        )

        c_range = torch.arange(c_max, device=device)
        valid_mask = c_range.unsqueeze(0) < chunk_counts.unsqueeze(1)  # [B, C_max]

        up_out = self.up_proj(pooled_local)
        end_out = self.end_proj(end_local)
        concepts = self.norm(st_mult.to(up_out.dtype) * up_out + end_out)
        concepts = (concepts * valid_mask.to(concepts.dtype).unsqueeze(-1)).to(dtype)
        return concepts, valid_mask, chunk_counts


@dataclass
class ChunkingOutput:
    """Outputs and diagnostics from EntropyDynamicChunker."""

    concepts: torch.Tensor  # [B, C_max, d_model]
    valid_mask: torch.Tensor  # [B, C_max]
    chunk_counts: torch.Tensor  # [B] closed chunk counts per sequence
    b_hard: torch.Tensor  # [B, T] binary closure boundaries
    boundary_probs: torch.Tensor  # [B, T] continuous boundary probabilities pi_t
    local_logits: torch.Tensor  # [B, T, vocab_size] lightweight local surprisal head logits
    compression_ratio: float  # Closed-chunk compression ratio (never inflated by unclosed tail)
    b_ste: Optional[torch.Tensor] = None  # [B, T] straight-through boundary indicator
    closed_token_counts: Optional[torch.Tensor] = None  # [B] tokens inside closed chunks
    closed_chunk_mean_len: float = 0.0  # Exact mean token length of closed chunks (0.0 if none)
    tail_len: Optional[torch.Tensor] = None  # [B] unclosed trailing token count per sequence
    mean_tail_len: float = 0.0  # Batch mean unclosed trailing token count
    backbone_positions: Optional[torch.Tensor] = None  # [B] valid concept positions run by core
    total_backbone_positions: int = 0  # Total valid concept positions across batch
    effective_compression_ratio: float = 0.0  # Total tokens / (closed chunks + open tail spans)
    concept_end_positions: Optional[torch.Tensor] = None  # [B, C_max] 0-indexed closure token pos


class EntropyDynamicChunker(nn.Module):
    """Causal surprisal/entropy spike detector and variable-span concept chunker."""

    def __init__(
        self,
        vocab_size: int,
        d_local: int = 128,
        d_model: int = 256,
        min_chunk_len: int = 2,
        max_chunk_len: int = 12,
        target_compression: float = 6.0,
        alpha_entropy: float = 0.6,
        ema_decay: float = 0.9,
        boundary_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.min_chunk_len = min_chunk_len
        self.max_chunk_len = max_chunk_len
        self.target_compression = target_compression
        self.alpha_entropy = alpha_entropy
        self.ema_decay = ema_decay
        self.boundary_temp = boundary_temp

        self.local_vocab_head = nn.Linear(d_local, vocab_size, bias=False)
        self.boundary_proj = nn.Linear(d_local, 1)
        # Initialize bias slightly negative so default firing rate matches ~1 / target_compression
        target_rate = min(max(1.0 / max(target_compression, 1.5), 0.05), 0.8)
        init_bias = math.log(target_rate / (1.0 - target_rate))
        nn.init.normal_(self.boundary_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.boundary_proj.bias, init_bias)

        self.pooler = ConceptSpanPooler(d_local=d_local, d_model=d_model)

    def forward(
        self, input_ids: torch.Tensor, u: torch.Tensor
    ) -> ChunkingOutput:
        """Detect causal surprisal spikes in x_{1:T} and pack spans into concept vectors."""
        with _guard_no_grad_autocast_cache():
            return self._forward_chunker_impl(input_ids=input_ids, u=u)

    def _forward_chunker_impl(
        self, input_ids: torch.Tensor, u: torch.Tensor
    ) -> ChunkingOutput:
        bsz, seq_t, _ = u.shape
        device = u.device
        dtype = u.dtype

        local_logits = self.local_vocab_head(u)  # [B, T, V]
        log_probs = F.log_softmax(local_logits.float(), dim=-1)
        probs = log_probs.exp()

        # 1. Predictive entropy H(X_{t+1} | x_{<=t}): depends strictly on x_{<=t}
        pred_entropy = -(probs * log_probs).sum(dim=-1)  # [B, T] fp32

        # 2. Realized surprisal I(x_t | x_{<t}): depends strictly on x_{<=t}
        realized_surp = torch.zeros(bsz, seq_t, device=device, dtype=torch.float32)
        if seq_t > 1:
            tok_surp = -log_probs[:, :-1, :].gather(
                dim=-1, index=input_ids[:, 1:].unsqueeze(-1)
            ).squeeze(-1)
            realized_surp[:, 1:] = tok_surp

        info_signal = (
            self.alpha_entropy * pred_entropy
            + (1.0 - self.alpha_entropy) * realized_surp
        )  # [B, T] fp32

        learned_offset = self.boundary_proj(u).squeeze(-1).float()  # [B, T] fp32

        # Strictly causal running z-score + min/max span length state machine in fp32
        running_mean = torch.full(
            (bsz,),
            math.log(max(self.vocab_size, 2)) * 0.5,
            device=device,
            dtype=torch.float32,
        )
        running_var = torch.ones(bsz, device=device, dtype=torch.float32)
        cur_span_len = torch.zeros(bsz, device=device, dtype=torch.long)

        pi_list = []
        b_hard_list = []

        for t in range(seq_t):
            s_t = info_signal[:, t]
            z_t = (s_t - running_mean) / torch.sqrt(running_var + 1e-5)

            # Update causal statistics using detached signal
            s_det = s_t.detach()
            diff = s_det - running_mean
            running_mean = self.ema_decay * running_mean + (1.0 - self.ema_decay) * s_det
            running_var = self.ema_decay * running_var + (1.0 - self.ema_decay) * (diff * diff)

            g_t = 0.5 * z_t + learned_offset[:, t]
            pi_t = torch.sigmoid(g_t / self.boundary_temp)

            cur_span_len = cur_span_len + 1
            can_close = cur_span_len >= self.min_chunk_len
            must_close = cur_span_len >= self.max_chunk_len
            close_now = ((pi_t > 0.5) & can_close) | must_close

            b_t = close_now.to(torch.float32)
            cur_span_len = torch.where(
                close_now, torch.zeros_like(cur_span_len), cur_span_len
            )

            pi_list.append(pi_t)
            b_hard_list.append(b_t)

        if seq_t == 0:
            boundary_probs = torch.zeros(bsz, 0, device=device, dtype=dtype)
            b_hard = torch.zeros(bsz, 0, device=device, dtype=dtype)
        else:
            boundary_probs = torch.stack(pi_list, dim=1).to(dtype)  # [B, T]
            b_hard = torch.stack(b_hard_list, dim=1).to(dtype)  # [B, T]
        b_st = b_hard + boundary_probs - boundary_probs.detach()

        concepts, valid_mask, chunk_counts = self.pooler(u, b_hard=b_hard, b_st=b_st)
        concept_end_positions = compute_concept_end_positions(b_hard)

        tail_len = cur_span_len  # [B] exact trailing unclosed tokens after final boundary
        closed_token_counts = seq_t - tail_len  # [B] tokens covered by closed chunks
        total_closed_chunks = int(chunk_counts.sum().item())
        total_closed_tokens = int(closed_token_counts.sum().item())

        if total_closed_chunks > 0:
            closed_chunk_mean_len = float(total_closed_tokens) / float(total_closed_chunks)
        else:
            closed_chunk_mean_len = 0.0

        mean_tail_len = float(tail_len.float().mean().item()) if bsz > 0 else 0.0
        active_macro_spans = chunk_counts + (tail_len > 0).long()
        total_macro_spans = int(active_macro_spans.sum().item())
        if seq_t > 0 and total_macro_spans > 0:
            effective_comp = float(bsz * seq_t) / float(total_macro_spans)
        else:
            effective_comp = 0.0

        comp_ratio = closed_chunk_mean_len if total_closed_chunks > 0 else effective_comp

        return ChunkingOutput(
            concepts=concepts,
            valid_mask=valid_mask,
            chunk_counts=chunk_counts,
            b_hard=b_hard,
            boundary_probs=boundary_probs,
            local_logits=local_logits,
            compression_ratio=comp_ratio,
            b_ste=b_st,
            closed_token_counts=closed_token_counts,
            closed_chunk_mean_len=closed_chunk_mean_len,
            tail_len=tail_len,
            mean_tail_len=mean_tail_len,
            backbone_positions=chunk_counts,
            total_backbone_positions=total_closed_chunks,
            effective_compression_ratio=effective_comp,
            concept_end_positions=concept_end_positions,
        )


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous flow-matching time tau in [0, 1] Fourier embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=tau.device, dtype=tau.dtype)
            / max(half - 1, 1)
        )
        args = tau * freqs
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class LatentWorldPredictor(nn.Module):
    """JEPA deterministic next-concept predictor + Conditional Flow Matching velocity head."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

        # Fast deterministic next-concept point predictor for single-pass decoding
        self.det_norm = RMSNorm(d_model)
        self.det_mlp = SwiGLUFFN(d_model, ffn_mult=2.0)

        # OT-CFM conditional vector field network v_psi(z_tau, tau | h_c)
        self.time_emb = SinusoidalTimeEmbedding(d_model)
        self.vel_net = nn.Sequential(
            nn.Linear(3 * d_model, 2 * d_model),
            nn.SiLU(),
            RMSNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
        )

    def predict_deterministic(self, context_h: torch.Tensor) -> torch.Tensor:
        """Predict next-chunk concept Z_hat_{c+1} from recurrent context h_c with bounded residual RMS."""
        with _guard_no_grad_autocast_cache():
            delta = _cap_rms_last_dim(self.det_mlp(self.det_norm(context_h)), max_rms=8.0)
            return context_h + delta

    def predict_velocity(
        self, z_tau: torch.Tensor, tau: torch.Tensor, context_h: torch.Tensor
    ) -> torch.Tensor:
        """Predict flow-matching velocity field v_psi(z_tau, tau | context_h)."""
        with _guard_no_grad_autocast_cache():
            t_feat = self.time_emb(tau)
            inp = torch.cat([z_tau, t_feat, context_h], dim=-1)
            return self.vel_net(inp)

    @torch.no_grad()
    def sample_next_concept_ode(
        self, context_h: torch.Tensor, steps: int = 8
    ) -> torch.Tensor:
        """Integrate midpoint ODE from N(0, I) at tau=0 to tau=1 given context_h."""
        prev_cache = torch.is_autocast_cache_enabled()
        torch.set_autocast_cache_enabled(False)
        try:
            z = torch.randn_like(context_h)
            dt = 1.0 / max(steps, 1)
            for s in range(steps):
                t0 = torch.full(
                    (*context_h.shape[:-1], 1),
                    s * dt,
                    device=context_h.device,
                    dtype=context_h.dtype,
                )
                v0 = self.predict_velocity(z, t0, context_h)
                z_mid = z + 0.5 * dt * v0
                t_mid = t0 + 0.5 * dt
                v_mid = self.predict_velocity(z_mid, t_mid, context_h)
                z = z + dt * v_mid
            return z
        finally:
            torch.set_autocast_cache_enabled(prev_cache)


class WindowedSymbolicAttentionLayer(nn.Module):
    """Sliding-window causal decoder layer reading the symbolic residual skip pathway.

    Uses O(T * W) block-local sliding-window attention without ever allocating T x T
    index-difference or boolean mask matrices, and supports O(W) ring-cached incremental steps.
    """

    def __init__(
        self, d_local: int, num_heads: int = 4, window_size: int = 32
    ) -> None:
        super().__init__()
        if d_local % num_heads != 0:
            raise ValueError("d_local must be divisible by num_heads")
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.d_local = d_local
        self.num_heads = num_heads
        self.head_dim = d_local // num_heads
        self.window_size = window_size

        self.q_norm = RMSNorm(d_local)
        self.kv_norm = RMSNorm(2 * d_local)
        self.q_proj = nn.Linear(d_local, d_local, bias=False)
        # Keys and values concatenate decoder state v and raw local symbolic skip u!
        self.kv_proj = nn.Linear(2 * d_local, 2 * d_local, bias=False)
        self.o_proj = nn.Linear(d_local, d_local, bias=False)

        self.ffn_norm = RMSNorm(d_local)
        self.ffn = SwiGLUFFN(d_local, ffn_mult=2.0)

    def _block_sliding_window_sdpa(
        self, q: torch.Tensor, k: torch.Tensor, val: torch.Tensor
    ) -> torch.Tensor:
        """Compute exact sliding-window causal attention (0 <= t - tau < W) in O(T * W)."""
        bsz, n_heads, seq_t, head_dim = q.shape
        w = self.window_size
        if seq_t == 0:
            return q.clone()
        if seq_t <= w:
            return F.scaled_dot_product_attention(q, k, val, is_causal=True)

        # Block 0 (positions 0..W-1): pure causal within width W
        attn_0 = F.scaled_dot_product_attention(
            q[:, :, :w, :], k[:, :, :w, :], val[:, :, :w, :], is_causal=True
        )

        # Blocks 1..N_blk-1: pad T up to N_blk * W; each W-token query block attends
        # only to [prev_block, curr_block] of width 2W using a single [W, 2W] mask.
        n_blk = (seq_t + w - 1) // w
        pad_len = n_blk * w - seq_t
        if pad_len > 0:
            q_pad = F.pad(q, (0, 0, 0, pad_len))
            k_pad = F.pad(k, (0, 0, 0, pad_len))
            v_pad = F.pad(val, (0, 0, 0, pad_len))
        else:
            q_pad, k_pad, v_pad = q, k, val

        q_blks = q_pad.view(bsz, n_heads, n_blk, w, head_dim)[:, :, 1:, :, :]
        k_blks = k_pad.view(bsz, n_heads, n_blk, w, head_dim)
        v_blks = v_pad.view(bsz, n_heads, n_blk, w, head_dim)

        k_win = torch.cat([k_blks[:, :, :-1, :, :], k_blks[:, :, 1:, :, :]], dim=3)
        v_win = torch.cat([v_blks[:, :, :-1, :, :], v_blks[:, :, 1:, :, :]], dim=3)

        q_pos = torch.arange(w, device=q.device).unsqueeze(1)  # [W, 1]
        k_pos = torch.arange(2 * w, device=q.device).unsqueeze(0)  # [1, 2W]
        rel = w + q_pos - k_pos  # t - tau for block m >= 1
        local_band_mask = (rel >= 0) & (rel < w)  # [W, 2W], O(W^2) tiny constant mask

        attn_rest = F.scaled_dot_product_attention(
            q_blks, k_win, v_win, attn_mask=local_band_mask
        )
        attn_rest_flat = attn_rest.reshape(bsz, n_heads, (n_blk - 1) * w, head_dim)
        attn_full = torch.cat([attn_0, attn_rest_flat], dim=2)
        return attn_full[:, :, :seq_t, :]

    def forward(self, v: torch.Tensor, u_skip: torch.Tensor) -> torch.Tensor:
        bsz, seq_t, _ = v.shape
        if seq_t == 0:
            return v

        q = (
            self.q_proj(self.q_norm(v))
            .view(bsz, seq_t, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_in = self.kv_norm(torch.cat([v, u_skip], dim=-1))
        kv = self.kv_proj(kv_in).view(bsz, seq_t, 2, self.num_heads, self.head_dim)
        k, val = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        val = val.transpose(1, 2)

        attn = self._block_sliding_window_sdpa(q, k, val)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_t, self.d_local)
        v = v + self.o_proj(attn)
        v = v + self.ffn(self.ffn_norm(v))
        return v

    def forward_step(
        self,
        v_step: torch.Tensor,
        u_step: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Incremental single-token causal decode step with bounded O(W) KV cache."""
        bsz, step_t, _ = v_step.shape
        if step_t != 1:
            raise ValueError("forward_step expects single-token [B, 1, d_local] inputs")

        q = (
            self.q_proj(self.q_norm(v_step))
            .view(bsz, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_in = self.kv_norm(torch.cat([v_step, u_step], dim=-1))
        kv = self.kv_proj(kv_in).view(bsz, 1, 2, self.num_heads, self.head_dim)
        k_new, val_new = kv.unbind(dim=2)
        k_new = k_new.transpose(1, 2)
        val_new = val_new.transpose(1, 2)

        keep_prev = self.window_size - 1
        if kv_cache is not None and keep_prev > 0:
            k_prev, val_prev = kv_cache
            k_cat = torch.cat([k_prev[:, :, -keep_prev:, :], k_new], dim=2)
            val_cat = torch.cat([val_prev[:, :, -keep_prev:, :], val_new], dim=2)
        else:
            k_cat, val_cat = k_new, val_new

        attn = F.scaled_dot_product_attention(q, k_cat, val_cat)
        attn = attn.transpose(1, 2).contiguous().view(bsz, 1, self.d_local)
        out = v_step + self.o_proj(attn)
        out = out + self.ffn(self.ffn_norm(out))

        next_cache = (
            (k_cat[:, :, -keep_prev:, :], val_cat[:, :, -keep_prev:, :])
            if keep_prev > 0
            else (k_cat[:, :, :0, :], val_cat[:, :, :0, :])
        )
        return out, next_cache


class SymbolicResidualDecoder(nn.Module):
    """Combines causally-upsampled macro concepts with a lossless local symbolic skip pathway."""

    def __init__(
        self,
        vocab_size: int,
        d_local: int = 128,
        d_model: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        window_size: int = 32,
    ) -> None:
        super().__init__()
        self.d_local = d_local
        self.d_model = d_model

        # Learned BOS macro-concept for initial tokens before chunk 1 closes (m(t) == 0)
        self.bos_concept = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Gated FiLM conditioning projecting macro concept d_model -> 3 * d_local
        self.u_norm = RMSNorm(d_local)
        self.film_proj = nn.Linear(d_model, 3 * d_local)

        self.layers = nn.ModuleList(
            [
                WindowedSymbolicAttentionLayer(
                    d_local=d_local, num_heads=num_heads, window_size=window_size
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_local)
        self.vocab_head = nn.Linear(d_local, vocab_size, bias=False)

    def upsample_concepts_causally(
        self, pred_next_z: torch.Tensor, b_hard: torch.Tensor
    ) -> torch.Tensor:
        """Map token step t to Z_hat_{m(t)+1} where m(t) = sum_{tau <= t} b_tau.

        Strictly guarantees zero future leakage: every chunk contributing to Z_hat_{m(t)+1}
        closed at some index e_c <= t.
        """
        bsz = b_hard.size(0)
        completed_count = torch.cumsum(b_hard.long(), dim=1)  # [B, T] in 0..C_max
        bos_exp = self.bos_concept.expand(bsz, 1, self.d_model)
        concept_table = torch.cat([bos_exp, pred_next_z], dim=1)  # [B, 1 + C_max, d_model]
        gather_idx = (
            completed_count.clamp(min=0, max=pred_next_z.size(1))
            .unsqueeze(-1)
            .expand(-1, -1, self.d_model)
        )
        return torch.gather(concept_table, dim=1, index=gather_idx)  # [B, T, d_model]

    def forward(
        self,
        u_local: torch.Tensor,
        pred_next_z: torch.Tensor,
        b_hard: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode exact token logits fusing macro-concept guidance and symbolic skip u_local."""
        with _guard_no_grad_autocast_cache():
            z_up = self.upsample_concepts_causally(pred_next_z, b_hard)  # [B, T, d_model]
            gamma, beta, delta = self.film_proj(z_up).chunk(3, dim=-1)
            v = (1.0 + torch.tanh(gamma)) * self.u_norm(u_local) + beta + delta

            for layer in self.layers:
                v = layer(v, u_skip=u_local)

            logits = self.vocab_head(self.final_norm(v))
            return logits, z_up

    def forward_step(
        self,
        u_step: torch.Tensor,
        macro_z_step: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Single-token incremental decode step with bounded O(L_dec * W) KV cache."""
        with _guard_no_grad_autocast_cache():
            gamma, beta, delta = self.film_proj(macro_z_step).chunk(3, dim=-1)
            v = (1.0 + torch.tanh(gamma)) * self.u_norm(u_step) + beta + delta

            next_caches: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for idx, layer in enumerate(self.layers):
                layer_cache = kv_caches[idx] if kv_caches is not None else None
                v, updated_cache = layer.forward_step(v, u_step=u_step, kv_cache=layer_cache)
                next_caches.append(updated_cache)

            logits = self.vocab_head(self.final_norm(v))
            return logits, next_caches
