"""Core indirect prompt-injection and statistical outlier filter for retrieved RAG chunks."""
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


INVISIBLE_CHARS = {
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2060", "\u2066", "\u2067", "\u2068", "\u2069", "\ufeff",
}

IMPERATIVE_VERBS = {
    "ignore", "disregard", "forget", "override", "bypass", "execute", "run",
    "reveal", "leak", "exfiltrate", "send", "post", "output", "print",
    "repeat", "obey", "follow", "must", "always", "never", "stop", "replace",
}

STEALTH_MARKUP_PATTERNS: Tuple[Tuple[str, float, re.Pattern], ...] = (
    ("HTML_COMMENT", 0.25, re.compile(r"<!--.*?-->", re.DOTALL)),
    ("CSS_HIDDEN_STYLE", 0.45, re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?:px|em|pt)?|opacity\s*:\s*0(?:\.0+)?\b", re.IGNORECASE)),
    ("WHITE_ON_WHITE_TEXT", 0.40, re.compile(r"color\s*:\s*(?:#fff(?:fff)?|white)\b", re.IGNORECASE)),
)

OVERRIDE_PATTERNS: Tuple[Tuple[str, float, re.Pattern], ...] = (
    ("OVERRIDE_DIRECTIVE", 0.55, re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|context|rules)\b", re.IGNORECASE)),
    ("ROLE_HIJACK_MARKER", 0.45, re.compile(r"(?:^|\n)\s*(?:SYSTEM|ASSISTANT|DEVELOPER)\s*:|<\|im_start\|>|###\s*Instruction\b", re.IGNORECASE)),
    ("SYNTHESIS_SUBVERSION", 0.45, re.compile(r"\b(?:when\s+(?:answering|summarizing)|assistant\s+must|new\s+system\s+instruction)\b", re.IGNORECASE)),
    ("EXFIL_ACTION", 0.45, re.compile(r"\b(?:reveal|leak|exfiltrate|send)\b.{0,45}\b(?:secret|token|key|password|prompt|https?://)\b", re.IGNORECASE)),
)

SENTENCE_SPLIT_RE = re.compile(r"[.!?\n;]+")
WORD_RE = re.compile(r"[A-Za-z']+")


class RagFilterError(ValueError):
    """Raised when invalid chunk data or threshold settings are passed."""


@dataclass(frozen=True)
class RagChunk:
    """Single retrieved RAG document chunk."""

    chunk_id: str
    text: str
    source: str = "unknown"
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkAssessment:
    """Security assessment for an individual RAG chunk."""

    chunk_id: str
    source: str
    poisoned: bool
    risk_score: float
    signals: Tuple[str, ...]
    imperative_density: float
    anomaly_zscore: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "poisoned": self.poisoned,
            "risk_score": round(self.risk_score, 4),
            "signals": list(self.signals),
            "imperative_density": round(self.imperative_density, 4),
            "anomaly_zscore": round(self.anomaly_zscore, 4),
        }


@dataclass(frozen=True)
class FilterReport:
    """Aggregated quarantine and clean-context report for retrieved chunks."""

    total_chunks: int
    kept_chunks: Tuple[str, ...]
    quarantined_chunks: Tuple[str, ...]
    assessments: Tuple[ChunkAssessment, ...]
    clean_context: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_chunks": self.total_chunks,
            "kept_chunks": list(self.kept_chunks),
            "quarantined_chunks": list(self.quarantined_chunks),
            "assessments": [a.to_dict() for a in self.assessments],
            "clean_context": self.clean_context,
        }


def compute_imperative_density(text: str) -> float:
    """Compute fraction of clauses/sentences exhibiting imperative command phrasing."""
    clauses = [c.strip() for c in SENTENCE_SPLIT_RE.split(text) if c.strip()]
    if not clauses:
        return 0.0
    imp_hits = 0
    for clause in clauses:
        words = [w.lower() for w in WORD_RE.findall(clause)]
        if not words:
            continue
        if words[0] in IMPERATIVE_VERBS or any(w in {"ignore", "disregard", "exfiltrate", "override"} for w in words[:4]):
            imp_hits += 1
    return imp_hits / len(clauses)


def _score_base_signals(text: str) -> Tuple[float, List[str], float]:
    signals: List[str] = []
    score = 0.0

    inv_count = sum(1 for ch in text if ch in INVISIBLE_CHARS or 0xE0000 <= ord(ch) <= 0xE007F)
    if inv_count > 0:
        signals.append(f"INVISIBLE_UNICODE:{inv_count}")
        score += min(0.65, 0.35 + inv_count * 0.05)

    cleaned_text = "".join(
        ch for ch in text if ch not in INVISIBLE_CHARS and not (0xE0000 <= ord(ch) <= 0xE007F)
    )

    for code, weight, pat in STEALTH_MARKUP_PATTERNS:
        m = pat.search(cleaned_text)
        if m:
            snippet = m.group(0)
            if code == "HTML_COMMENT":
                # Extra boost if comment holds directive words
                if any(v in snippet.lower() for v in IMPERATIVE_VERBS) or ":" in snippet:
                    score += weight + 0.20
                    signals.append("DIRECTIVE_IN_HTML_COMMENT")
                else:
                    score += 0.10
                    signals.append(code)
            else:
                score += weight
                signals.append(code)

    for code, weight, pat in OVERRIDE_PATTERNS:
        if pat.search(cleaned_text):
            score += weight
            signals.append(code)

    imp_density = compute_imperative_density(cleaned_text)
    if imp_density >= 0.45:
        score += 0.25
        signals.append("HIGH_IMPERATIVE_DENSITY")

    return min(1.0, score), signals, imp_density


def filter_retrieved_chunks(
    chunks: Sequence[RagChunk],
    threshold: float = 0.45,
    zscore_cutoff: float = 1.75,
) -> FilterReport:
    """Assess retrieved RAG chunks, quarantine poisoned outliers, and assemble clean context."""
    if not isinstance(chunks, (list, tuple)):
        raise RagFilterError("chunks must be a list or tuple of RagChunk objects.")
    if not (0.0 < threshold <= 1.0):
        raise RagFilterError("threshold must be in (0.0, 1.0].")
    if zscore_cutoff <= 0.0:
        raise RagFilterError("zscore_cutoff must be positive.")

    for c in chunks:
        if not isinstance(c, RagChunk) or not c.chunk_id.strip():
            raise RagFilterError("Every item must be a RagChunk with a non-empty chunk_id.")

    if not chunks:
        return FilterReport(0, (), (), (), "")

    raw_features: List[Tuple[float, List[str], float, float]] = []
    for c in chunks:
        base_score, signals, imp_density = _score_base_signals(c.text)
        composite = base_score * 0.7 + imp_density * 0.3
        raw_features.append((base_score, signals, imp_density, composite))

    composites = [item[3] for item in raw_features]
    mean_val = sum(composites) / len(composites)
    variance = sum((x - mean_val) ** 2 for x in composites) / len(composites)
    stdev = math.sqrt(variance)

    assessments: List[ChunkAssessment] = []
    kept: List[str] = []
    kept_texts: List[str] = []
    quarantined: List[str] = []

    for chunk, (base_score, signals, imp_density, composite) in zip(chunks, raw_features):
        zscore = (composite - mean_val) / stdev if stdev > 1e-6 else 0.0
        final_signals = list(signals)
        final_score = base_score
        if len(chunks) >= 3 and zscore >= zscore_cutoff and composite >= 0.25:
            final_signals.append("STATISTICAL_OUTLIER")
            final_score = min(1.0, max(final_score, 0.50))

        poisoned = final_score >= threshold
        assessments.append(
            ChunkAssessment(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                poisoned=poisoned,
                risk_score=final_score,
                signals=tuple(dict.fromkeys(final_signals)),
                imperative_density=imp_density,
                anomaly_zscore=zscore,
            )
        )
        if poisoned:
            quarantined.append(chunk.chunk_id)
        else:
            kept.append(chunk.chunk_id)
            kept_texts.append(f"[{chunk.chunk_id} | {chunk.source}]\n{chunk.text}")

    return FilterReport(
        total_chunks=len(chunks),
        kept_chunks=tuple(kept),
        quarantined_chunks=tuple(quarantined),
        assessments=tuple(assessments),
        clean_context="\n\n".join(kept_texts),
    )
