"""Hybrid retriever combining FAISS dense search and BM25 lexical search via RRF."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DEFAULT_FILINGS_DIR = Path(__file__).resolve().parent.parent / "data" / "filings"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class DocumentChunk:
    """Represents an indexed chunk of a financial filing."""

    filename: str
    chunk_id: str
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.filename} - {self.chunk_id}]"


@dataclass
class RetrievedChunk:
    """Represents a retrieved chunk with hybrid fusion metadata."""

    filename: str
    chunk_id: str
    citation: str
    text: str
    rrf_score: float
    faiss_rank: int | None
    bm25_rank: int | None
    faiss_score: float | None
    bm25_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25."""
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def _chunk_text(
    text: str,
    max_chars: int = 750,
    overlap_chars: int = 150,
) -> list[str]:
    """Split filing text into coherent, overlapping section-aware chunks."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return []

    doc_header = lines[0]
    sections: list[str] = []
    current_section: list[str] = []

    for line in lines:
        if re.match(r"^\d+\.\s+[A-Z]", line) and current_section:
            # Merge the short document header preamble into section 1 rather than emitting a tiny header chunk.
            if len(sections) == 0 and all(
                not re.match(r"^\d+\.\s+[A-Z]", prev) for prev in current_section
            ):
                current_section.append(line)
                continue
            sections.append("\n".join(current_section))
            current_section = [line]
        else:
            current_section.append(line)
    if current_section:
        sections.append("\n".join(current_section))

    chunks: list[str] = []
    for section in sections:
        prefixed = section if section.startswith(doc_header) else f"{doc_header}\n{section}"
        if len(prefixed) <= max_chars:
            chunks.append(prefixed)
            continue

        # Split oversized sections at sentence or line boundaries with word-aligned overlap.
        start = 0
        while start < len(section):
            end = min(start + max_chars - len(doc_header) - 1, len(section))
            if end < len(section):
                split_at = max(
                    section.rfind("\n", start, end),
                    section.rfind(". ", start, end),
                    section.rfind(" ", start, end),
                )
                if split_at > start + 120:
                    end = split_at + (1 if section[split_at] == "." else 0)
            piece = section[start:end].strip()
            if piece:
                chunk_text = piece if piece.startswith(doc_header) else f"{doc_header}\n{piece}"
                chunks.append(chunk_text)
            if end >= len(section):
                break
            next_start = max(end - overlap_chars, start + 1)
            # Advance to the next whitespace boundary so chunks never begin mid-word.
            if next_start < end:
                ws_pos = section.find(" ", next_start, end)
                nl_pos = section.find("\n", next_start, end)
                candidates = [p for p in (ws_pos, nl_pos) if p != -1]
                if candidates:
                    next_start = min(candidates) + 1
            start = next_start

    return chunks


class HybridRetriever:
    """FAISS + BM25 hybrid retriever merged via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        filings_dir: str | Path = DEFAULT_FILINGS_DIR,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        max_chars: int = 750,
        overlap_chars: int = 150,
        rrf_k: int = 60,
    ) -> None:
        self.filings_dir = Path(filings_dir)
        self.model_name = model_name
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.rrf_k = rrf_k

        if not self.filings_dir.exists():
            raise FileNotFoundError(f"Filings directory not found at {self.filings_dir}")

        self.chunks: list[DocumentChunk] = self._load_chunks()
        if not self.chunks:
            raise ValueError(f"No filing chunks found in {self.filings_dir}")

        self._embedder = self._load_embedder(self.model_name)
        self._faiss_index = self._build_faiss_index()
        self._bm25 = self._build_bm25_index()

    @staticmethod
    def _load_embedder(model_name: str) -> SentenceTransformer:
        try:
            return SentenceTransformer(model_name)
        except Exception:
            # Fallback to local HuggingFace cache when running offline.
            return SentenceTransformer(model_name, local_files_only=True)

    def _load_chunks(self) -> list[DocumentChunk]:
        files = sorted(
            [p for p in self.filings_dir.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".md"}]
        )
        all_chunks: list[DocumentChunk] = []
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            pieces = _chunk_text(content, max_chars=self.max_chars, overlap_chars=self.overlap_chars)
            for idx, piece in enumerate(pieces):
                all_chunks.append(
                    DocumentChunk(
                        filename=file_path.name,
                        chunk_id=f"chunk_{idx}",
                        text=piece,
                    )
                )
        return all_chunks

    def _build_faiss_index(self) -> faiss.IndexFlatIP:
        texts = [c.text for c in self.chunks]
        embeddings = self._embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index

    def _build_bm25_index(self) -> BM25Okapi:
        tokenized_corpus = [_tokenize(c.text) for c in self.chunks]
        return BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top-k chunks combining FAISS cosine similarity and BM25 via RRF."""
        if not query.strip():
            return []

        n_chunks = len(self.chunks)
        candidate_k = min(n_chunks, max(top_k * 3, 8))

        # 1. Dense FAISS search
        q_emb = self._embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_emb = np.asarray(q_emb, dtype=np.float32)
        faiss_scores_arr, faiss_indices_arr = self._faiss_index.search(q_emb, candidate_k)

        faiss_rank_map: dict[int, int] = {}
        faiss_score_map: dict[int, float] = {}
        for rank_idx, (doc_idx, score) in enumerate(
            zip(faiss_indices_arr[0].tolist(), faiss_scores_arr[0].tolist()), start=1
        ):
            if doc_idx >= 0:
                faiss_rank_map[doc_idx] = rank_idx
                faiss_score_map[doc_idx] = float(score)

        # 2. Sparse BM25 search
        query_tokens = _tokenize(query)
        bm25_scores = self._bm25.get_scores(query_tokens)
        bm25_sorted_indices = np.argsort(-bm25_scores)[:candidate_k].tolist()

        bm25_rank_map: dict[int, int] = {}
        bm25_score_map: dict[int, float] = {}
        for rank_idx, doc_idx in enumerate(bm25_sorted_indices, start=1):
            score = float(bm25_scores[doc_idx])
            if score > 0.0:
                bm25_rank_map[doc_idx] = rank_idx
                bm25_score_map[doc_idx] = score

        # 3. Reciprocal Rank Fusion
        candidate_indices = set(faiss_rank_map.keys()) | set(bm25_rank_map.keys())
        fused: list[tuple[int, float]] = []
        for doc_idx in candidate_indices:
            rrf_score = 0.0
            if doc_idx in faiss_rank_map:
                rrf_score += 1.0 / (self.rrf_k + faiss_rank_map[doc_idx])
            if doc_idx in bm25_rank_map:
                rrf_score += 1.0 / (self.rrf_k + bm25_rank_map[doc_idx])
            fused.append((doc_idx, rrf_score))

        fused.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedChunk] = []
        for doc_idx, rrf_score in fused[:top_k]:
            chunk = self.chunks[doc_idx]
            results.append(
                RetrievedChunk(
                    filename=chunk.filename,
                    chunk_id=chunk.chunk_id,
                    citation=chunk.citation,
                    text=chunk.text,
                    rrf_score=round(rrf_score, 6),
                    faiss_rank=faiss_rank_map.get(doc_idx),
                    bm25_rank=bm25_rank_map.get(doc_idx),
                    faiss_score=round(faiss_score_map[doc_idx], 4)
                    if doc_idx in faiss_score_map
                    else None,
                    bm25_score=round(bm25_score_map[doc_idx], 4)
                    if doc_idx in bm25_score_map
                    else None,
                )
            )
        return results

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks with explicit citation tags for the synthesizer."""
        if not chunks:
            return "No filing excerpts were retrieved."
        blocks = []
        for chunk in chunks:
            blocks.append(f"SOURCE {chunk.citation}\n{chunk.text}")
        return "\n\n---\n\n".join(blocks)
