from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

from .models import Chunk

CHAPTER_PATTERNS = [
    re.compile(r"^\s*chapter\s+\d+", re.IGNORECASE),
    re.compile(r"^\s*unit\s+\d+", re.IGNORECASE),
    re.compile(r"^\s*lesson\s+\d+", re.IGNORECASE),
]


class IngestedIndex:
    def __init__(self, chunks: list[Chunk], vectorizer: TfidfVectorizer, chunk_matrix, chapter_matrix, chapter_names: list[str]):
        self.chunks = chunks
        self.vectorizer = vectorizer
        self.chunk_matrix = chunk_matrix
        self.chapter_matrix = chapter_matrix
        self.chapter_names = chapter_names



def _normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()



def _detect_chapter(line: str) -> bool:
    return any(p.match(line) for p in CHAPTER_PATTERNS)



def _extract_pages(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(_normalize_whitespace(text))
    return pages



def _chapterize_pages(pages: list[str]) -> list[tuple[str, int, str]]:
    sections: list[tuple[str, int, str]] = []
    current_chapter = "General"

    for page_no, page_text in enumerate(pages, start=1):
        chapter_candidate = None
        # Use first sentence fragment as a rough heading detector.
        for fragment in re.split(r"[.!?]", page_text[:220]):
            fragment = fragment.strip()
            if fragment and _detect_chapter(fragment):
                chapter_candidate = fragment
                break

        if chapter_candidate:
            current_chapter = chapter_candidate

        sections.append((current_chapter, page_no, page_text))

    return sections



def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks



def build_index(pdf_dir: Path, chunk_size: int = 220, overlap: int = 40) -> IngestedIndex:
    chunks: list[Chunk] = []

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    for pdf_path in pdf_files:
        pages = _extract_pages(pdf_path)
        sections = _chapterize_pages(pages)

        grouped_by_chapter: dict[str, list[tuple[int, str]]] = {}
        for chapter, page_no, text in sections:
            grouped_by_chapter.setdefault(chapter, []).append((page_no, text))

        for chapter_name, chapter_pages in grouped_by_chapter.items():
            chapter_pages = sorted(chapter_pages, key=lambda x: x[0])
            chapter_text = " ".join(text for _, text in chapter_pages)
            text_chunks = _chunk_text(chapter_text, chunk_size=chunk_size, overlap=overlap)

            for i, text in enumerate(text_chunks):
                c = Chunk(
                    chunk_id=f"{pdf_path.stem}:{chapter_name}:{i}",
                    source_file=pdf_path.name,
                    chapter=chapter_name,
                    text=text,
                    page_start=chapter_pages[0][0],
                    page_end=chapter_pages[-1][0],
                )
                chunks.append(c)

    corpus = [c.text for c in chunks]
    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), stop_words="english")
    chunk_matrix = vectorizer.fit_transform(corpus)

    chapter_to_text: dict[str, str] = {}
    for c in chunks:
        chapter_to_text.setdefault(c.chapter, "")
        chapter_to_text[c.chapter] += " " + c.text

    chapter_names = sorted(chapter_to_text.keys())
    chapter_docs = [chapter_to_text[ch] for ch in chapter_names]
    chapter_matrix = vectorizer.transform(chapter_docs)

    return IngestedIndex(
        chunks=chunks,
        vectorizer=vectorizer,
        chunk_matrix=chunk_matrix,
        chapter_matrix=chapter_matrix,
        chapter_names=chapter_names,
    )



def save_index(index: IngestedIndex, index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = index_dir / "chunks.json"
    vec_path = index_dir / "vectorizer.pkl"
    mats_path = index_dir / "matrices.pkl"

    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump([c.to_dict() for c in index.chunks], f, ensure_ascii=False)

    with vec_path.open("wb") as f:
        pickle.dump(index.vectorizer, f)

    with mats_path.open("wb") as f:
        pickle.dump(
            {
                "chunk_matrix": index.chunk_matrix,
                "chapter_matrix": index.chapter_matrix,
                "chapter_names": index.chapter_names,
            },
            f,
        )



def load_index(index_dir: Path) -> IngestedIndex:
    chunks_path = index_dir / "chunks.json"
    vec_path = index_dir / "vectorizer.pkl"
    mats_path = index_dir / "matrices.pkl"

    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = [Chunk.from_dict(x) for x in json.load(f)]

    with vec_path.open("rb") as f:
        vectorizer = pickle.load(f)

    with mats_path.open("rb") as f:
        mats = pickle.load(f)

    return IngestedIndex(
        chunks=chunks,
        vectorizer=vectorizer,
        chunk_matrix=mats["chunk_matrix"],
        chapter_matrix=mats["chapter_matrix"],
        chapter_names=mats["chapter_names"],
    )
