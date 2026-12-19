"""Pillar C: Entropy-Guided Dynamic Concept Chunking, JEPA/CFM World Predictor,
and Fine-Grained Symbolic Residual Skip Decoder.

Guarantees strict zero future-token leakage via causal chunk-closure counting:
m(t) = sum_{tau <= t} b_tau, binding token step t to predicted concept Z_hat_{m(t)+1}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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
        h = self.tok_emb(input_ids)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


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
        """Pool completed spans strictly from tokens within each closed chunk.

        Args:
            u: [B, T, d_local] causal local features.
            b_hard: [B, T] binary float tensor (1.0 where token t closes a chunk).
            b_st: Optional [B, T] straight-through boundary tensor (1.0 forward, grad to pi_t).
        Returns:
            concepts: [B, C_max, d_model] pooled concept vectors.
            valid_mask: [B, C_max] boolean mask for valid chunks per sample.
            chunk_counts: [B] integer count of closed chunks per sample.
        """
        bsz, seq_t, _ = u.shape
        device = u.device
        dtype = u.dtype

        if b_st is None:
            b_st = b_hard

        chunk_counts = b_hard.long().sum(dim=1)  # [B]
        c_max = int(chunk_counts.max().item())

        if c_max == 0:
            empty_z = torch.zeros(bsz, 1, self.d_model, device=device, dtype=dtype)
            empty_mask = torch.zeros(bsz, 1, device=device, dtype=torch.bool)
            return empty_z, empty_mask, chunk_counts

        # Token t belongs to 0-indexed chunk_id = cumsum(b_hard) - b_hard
        completed_upto_t = torch.cumsum(b_hard.long(), dim=1)  # [B, T]
        tok_chunk_id = completed_upto_t - b_hard.long()  # [B, T]

        c_range = torch.arange(c_max, device=device)
        valid_mask = c_range.unsqueeze(0) < chunk_counts.unsqueeze(1)  # [B, C_max]

        # [B, C_max, T]: True iff token t is inside closed chunk c
        in_chunk = (
            tok_chunk_id.unsqueeze(1) == c_range.view(1, c_max, 1)
        ) & valid_mask.unsqueeze(-1)
        is_end_tok = in_chunk & (b_hard.unsqueeze(1) > 0.5)  # [B, C_max, T]

        # Safe softmax mask: for padded rows (~valid_mask), unmask index 0 to prevent NaN,
        # then zero out the entire padded concept vector afterwards.
        t_zero = torch.zeros(1, 1, seq_t, device=device, dtype=torch.bool)
        t_zero[:, :, 0] = True
        safe_in_chunk = torch.where(valid_mask.unsqueeze(-1), in_chunk, t_zero)

        raw_scores = self.pool_score(u).squeeze(-1).unsqueeze(1).expand(-1, c_max, -1)
        masked_scores = raw_scores.masked_fill(~safe_in_chunk, float("-inf"))
        attn_weights = F.softmax(masked_scores, dim=-1)  # exact 0.0 outside [s_c, e_c]

        pooled_local = torch.einsum("bct,btd->bcd", attn_weights, u)
        end_local = torch.einsum("bct,btd->bcd", is_end_tok.to(dtype), u)

        # Straight-through boundary multiplier: forward value is 1.0 on valid chunks,
        # backward passes gradient directly to boundary probability pi_{e_c}.
        st_mult = (is_end_tok.to(dtype) * b_st.unsqueeze(1)).sum(dim=-1, keepdim=True)

        concepts = self.norm(st_mult * self.up_proj(pooled_local) + self.end_proj(end_local))
        concepts = concepts * valid_mask.to(dtype).unsqueeze(-1)
        return concepts, valid_mask, chunk_counts


@dataclass
class ChunkingOutput:
    """Outputs and diagnostics from EntropyDynamicChunker."""

    concepts: torch.Tensor  # [B, C_max, d_model]
    valid_mask: torch.Tensor  # [B, C_max]
    chunk_counts: torch.Tensor  # [B]
    b_hard: torch.Tensor  # [B, T] binary closure boundaries
    boundary_probs: torch.Tensor  # [B, T] continuous boundary probabilities pi_t
    local_logits: torch.Tensor  # [B, T, vocab_size] lightweight local surprisal head logits
    compression_ratio: float  # T / max(mean_chunks, 1)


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
        bsz, seq_t, _ = u.shape
        device = u.device
        dtype = u.dtype

        local_logits = self.local_vocab_head(u)  # [B, T, V]
        log_probs = F.log_softmax(local_logits, dim=-1)
        probs = log_probs.exp()

        # 1. Predictive entropy H(X_{t+1} | x_{<=t}): depends strictly on x_{<=t}
        pred_entropy = -(probs * log_probs).sum(dim=-1)  # [B, T]

        # 2. Realized surprisal I(x_t | x_{<t}): depends strictly on x_{<=t}
        realized_surp = torch.zeros(bsz, seq_t, device=device, dtype=dtype)
        if seq_t > 1:
            tok_surp = -log_probs[:, :-1, :].gather(
                dim=-1, index=input_ids[:, 1:].unsqueeze(-1)
            ).squeeze(-1)
            realized_surp[:, 1:] = tok_surp

        info_signal = (
            self.alpha_entropy * pred_entropy
            + (1.0 - self.alpha_entropy) * realized_surp
        )  # [B, T]

        learned_offset = self.boundary_proj(u).squeeze(-1)  # [B, T]

        # Strictly causal running z-score + min/max span length state machine
        running_mean = torch.full(
            (bsz,), math.log(max(self.vocab_size, 2)) * 0.5, device=device, dtype=dtype
        )
        running_var = torch.ones(bsz, device=device, dtype=dtype)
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

            b_t = close_now.to(dtype)
            cur_span_len = torch.where(
                close_now, torch.zeros_like(cur_span_len), cur_span_len
            )

            pi_list.append(pi_t)
            b_hard_list.append(b_t)

        boundary_probs = torch.stack(pi_list, dim=1)  # [B, T]
        b_hard = torch.stack(b_hard_list, dim=1)  # [B, T]
        b_st = b_hard + boundary_probs - boundary_probs.detach()

        concepts, valid_mask, chunk_counts = self.pooler(u, b_hard=b_hard, b_st=b_st)

        mean_chunks = max(float(chunk_counts.float().mean().item()), 1.0)
        comp_ratio = float(seq_t) / mean_chunks

        return ChunkingOutput(
            concepts=concepts,
            valid_mask=valid_mask,
            chunk_counts=chunk_counts,
            b_hard=b_hard,
            boundary_probs=boundary_probs,
            local_logits=local_logits,
            compression_ratio=comp_ratio,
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
        """Predict next-chunk concept Z_hat_{c+1} from recurrent context h_c."""
        return context_h + self.det_mlp(self.det_norm(context_h))

    def predict_velocity(
        self, z_tau: torch.Tensor, tau: torch.Tensor, context_h: torch.Tensor
    ) -> torch.Tensor:
        """Predict flow-matching velocity field v_psi(z_tau, tau | context_h)."""
        t_feat = self.time_emb(tau)
        inp = torch.cat([z_tau, t_feat, context_h], dim=-1)
        return self.vel_net(inp)

    @torch.no_grad()
    def sample_next_concept_ode(
        self, context_h: torch.Tensor, steps: int = 8
    ) -> torch.Tensor:
        """Integrate midpoint ODE from N(0, I) at tau=0 to tau=1 given context_h."""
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


class WindowedSymbolicAttentionLayer(nn.Module):
    """Sliding-window causal decoder layer reading the symbolic residual skip pathway."""

    def __init__(
        self, d_local: int, num_heads: int = 4, window_size: int = 32
    ) -> None:
        super().__init__()
        if d_local % num_heads != 0:
            raise ValueError("d_local must be divisible by num_heads")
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

    def forward(self, v: torch.Tensor, u_skip: torch.Tensor) -> torch.Tensor:
        bsz, seq_t, _ = v.shape
        device = v.device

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

        # Banded causal mask: True iff 0 <= t - tau < window_size (never attends to tau > t)
        idx = torch.arange(seq_t, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [T, T]
        band_causal_mask = (diff >= 0) & (diff < self.window_size)

        attn = F.scaled_dot_product_attention(
            q, k, val, attn_mask=band_causal_mask
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_t, self.d_local)
        v = v + self.o_proj(attn)
        v = v + self.ffn(self.ffn_norm(v))
        return v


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
        z_up = self.upsample_concepts_causally(pred_next_z, b_hard)  # [B, T, d_model]
        gamma, beta, delta = self.film_proj(z_up).chunk(3, dim=-1)
        v = (1.0 + torch.tanh(gamma)) * self.u_norm(u_local) + beta + delta

        for layer in self.layers:
            v = layer(v, u_skip=u_local)

        logits = self.vocab_head(self.final_norm(v))
        return logits, z_up
