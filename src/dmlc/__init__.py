"""DMLC: Decoupled Memory, Latent-Recurrence & Concept-Chunking PyTorch Prototype."""

from .memory import EntitySlotRegistry, MemoryOutput, ProductKeyExternalMemory
from .recurrent_core import LoopedReasoningCore, RecurrentOutput
from .concept_chunker import (
    CausalLocalEncoder,
    EntropyDynamicChunker,
    ChunkingOutput,
    LatentWorldPredictor,
    SymbolicResidualDecoder,
)
from .losses import (
    ConditionalFlowMatchingLoss,
    CounterfactualFactPerturber,
    CounterfactualLossOutput,
    DMLCCompositeLoss,
    PonderKLRegularizer,
    VICRegLoss,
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
    "VICRegLoss",
    "PonderKLRegularizer",
    "ConditionalFlowMatchingLoss",
    "CounterfactualFactPerturber",
    "CounterfactualLossOutput",
    "DMLCCompositeLoss",
    "BeyondMoEConfig",
    "BeyondMoEModel",
]
