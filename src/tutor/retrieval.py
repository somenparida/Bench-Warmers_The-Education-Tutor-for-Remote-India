from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .ingest import IngestedIndex
from .models import Chunk, RetrievalResult



def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if len(scores) <= k:
        return np.argsort(scores)[::-1]
    idx = np.argpartition(scores, -k)[-k:]
    return idx[np.argsort(scores[idx])[::-1]]



def retrieve_baseline(index: IngestedIndex, question: str, top_k_chunks: int = 8) -> RetrievalResult:
    q_vec = index.vectorizer.transform([question])
    scores = cosine_similarity(q_vec, index.chunk_matrix).flatten()
    best = _top_indices(scores, top_k_chunks)

    selected = [index.chunks[i] for i in best]
    score_map = {index.chunks[i].chunk_id: float(scores[i]) for i in best}

    return RetrievalResult(chunks=selected, score_map=score_map, pruned_chapters=[])



def retrieve_pruned(
    index: IngestedIndex,
    question: str,
    top_n_chapters: int = 3,
    top_k_chunks: int = 8,
) -> RetrievalResult:
    q_vec = index.vectorizer.transform([question])

    chapter_scores = cosine_similarity(q_vec, index.chapter_matrix).flatten()
    chapter_best = _top_indices(chapter_scores, top_n_chapters)
    chosen_chapters = [index.chapter_names[i] for i in chapter_best]

    candidate_indices = [i for i, c in enumerate(index.chunks) if c.chapter in chosen_chapters]
    if not candidate_indices:
        return retrieve_baseline(index=index, question=question, top_k_chunks=top_k_chunks)

    sub_matrix = index.chunk_matrix[candidate_indices]
    sub_scores = cosine_similarity(q_vec, sub_matrix).flatten()
    local_best = _top_indices(sub_scores, top_k_chunks)

    selected_indices = [candidate_indices[i] for i in local_best]
    selected = [index.chunks[i] for i in selected_indices]
    score_map = {index.chunks[i].chunk_id: float(cosine_similarity(q_vec, index.chunk_matrix[i]).flatten()[0]) for i in selected_indices}

    return RetrievalResult(chunks=selected, score_map=score_map, pruned_chapters=chosen_chapters)



def render_context(chunks: list[Chunk], max_chars: int = 14000) -> str:
    parts: list[str] = []
    used = 0

    for c in chunks:
        block = (
            f"[SOURCE: {c.source_file} | CHAPTER: {c.chapter} | PAGES: {c.page_start}-{c.page_end}]\n"
            f"{c.text}\n"
        )
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)

    return "\n".join(parts)
