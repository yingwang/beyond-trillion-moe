"""DMLC: Decoupled Memory, Latent-Recurrence & Concept-Chunking PyTorch Prototype."""

from .memory import EntitySlotRegistry, MemoryOutput, ProductKeyExternalMemory
from .recurrent_core import LoopedReasoningCore, RecurrentOutput
from .concept_chunker import (
    CausalLocalEncoder,
    EntropyDynamicChunker,
    ChunkingOutput,
    LatentWorldPredictor,
    SymbolicResidualDecoder,
    build_pre_answer_concept_mask,
    compute_concept_end_positions,
)
from .losses import (
    ConditionalFlowMatchingLoss,
    CounterfactualFactPerturber,
    CounterfactualLossOutput,
    DMLCCompositeLoss,
    PonderKLRegularizer,
    VICRegLoss,
    evaluate_pre_answer_hit_rate,
)
from .model import BeyondMoEConfig, BeyondMoEModel

__all__ = [
    "ProductKeyExternalMemory",
    "MemoryOutput",
    "EntitySlotRegistry",
    "LoopedReasoningCore",
    "RecurrentOutput",
    "CausalLocalEncoder",
    "EntropyDynamicChunker",
    "ChunkingOutput",
    "LatentWorldPredictor",
    "SymbolicResidualDecoder",
    "compute_concept_end_positions",
    "build_pre_answer_concept_mask",
    "VICRegLoss",
    "PonderKLRegularizer",
    "ConditionalFlowMatchingLoss",
    "CounterfactualFactPerturber",
    "CounterfactualLossOutput",
    "DMLCCompositeLoss",
    "evaluate_pre_answer_hit_rate",
    "BeyondMoEConfig",
    "BeyondMoEModel",
]
