"""DMLC: Decoupled Memory, Latent-Recurrence & Concept-Chunking PyTorch Prototype."""

from .memory import ProductKeyExternalMemory, MemoryOutput
from .recurrent_core import LoopedReasoningCore, RecurrentOutput
from .concept_chunker import (
    CausalLocalEncoder,
    EntropyDynamicChunker,
    ChunkingOutput,
    LatentWorldPredictor,
    SymbolicResidualDecoder,
)
from .losses import (
    VICRegLoss,
    PonderKLRegularizer,
    ConditionalFlowMatchingLoss,
    CounterfactualFactPerturber,
    DMLCCompositeLoss,
)
from .model import BeyondMoEConfig, BeyondMoEModel

__all__ = [
    "ProductKeyExternalMemory",
    "MemoryOutput",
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
    "DMLCCompositeLoss",
    "BeyondMoEConfig",
    "BeyondMoEModel",
]
