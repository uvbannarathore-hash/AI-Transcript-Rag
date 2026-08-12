from typing import List

import numpy as np

from backend import config, gemini_service
from backend.models import Transcript
from backend.session_store import RagChunk


def build_chunks(transcript: Transcript) -> List[RagChunk]:
    """Group consecutive segments into small windows, embed each window.

    Grouping (rather than embedding every single line) keeps embedding calls
    cheap while still giving good enough granularity for timestamp citations.
    """
    segments = transcript.segments
    if not segments:
        return []

    raw_chunks = []
    window = config.CHUNK_WINDOW
    for i in range(0, len(segments), window):
        group = segments[i : i + window]
        speakers = sorted(set(s.speaker for s in group))
        text = "\n".join(f"{s.speaker}: {s.text}" for s in group)
        raw_chunks.append(
            {
                "speaker": ", ".join(speakers),
                "start_time": group[0].start_time,
                "end_time": group[-1].start_time,
                "text": text,
            }
        )

    embeddings = gemini_service.embed_texts([c["text"] for c in raw_chunks])

    return [
        RagChunk(
            speaker=c["speaker"],
            start_time=c["start_time"],
            end_time=c["end_time"],
            text=c["text"],
            embedding=emb,
        )
        for c, emb in zip(raw_chunks, embeddings)
    ]


def _cosine_sim(a: List[float], b: List[float]) -> float:
    a, b = np.array(a), np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
    return float(np.dot(a, b) / denom)


def retrieve(question: str, chunks: List[RagChunk], top_k: int = None) -> List[RagChunk]:
    if not chunks:
        return []
    top_k = top_k or config.TOP_K
    query_emb = gemini_service.embed_text(question, task_type="RETRIEVAL_QUERY")

    scored = [(_cosine_sim(query_emb, c.embedding), c) for c in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]
