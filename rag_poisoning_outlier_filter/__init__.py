"""RAG Poisoning Outlier Filter for sanitizing retrieved chunks before LLM synthesis."""
from .core import (
    ChunkAssessment,
    FilterReport,
    RagChunk,
    RagFilterError,
    compute_imperative_density,
    filter_retrieved_chunks,
)

__version__ = "0.1.0"
__all__ = [
    "ChunkAssessment",
    "FilterReport",
    "RagChunk",
    "RagFilterError",
    "compute_imperative_density",
    "filter_retrieved_chunks",
]
