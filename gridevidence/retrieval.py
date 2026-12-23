"""Technical knowledge chunking, leakage filtering, and exact cosine retrieval.

Uses CPU-local MiniLM embeddings (sentence-transformers/all-MiniLM-L6-v2) with
scikit-learn exact cosine similarity and local hash-invalidated caching.
All retrieved text is treated strictly as literal untrusted evidence, never as
executable instructions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

FORBIDDEN_PATH_TOKENS = ("evaluation", "gold", "questions", "rubric")

# Paragraph-level leakage filter rules for the companion Psaras et al. (2020) study.
# Blocks Abstract, dataset-specific experimental outcomes, figure-result captions,
# and fault-case labels while preserving general CH-MMC / HVDC technical definitions.
COMPANION_LEAKAGE_PATTERNS = (
    re.compile(r"^\s*abstract\b", re.I),
    re.compile(r"\bfig\.?\s*(?:4|7|8|9|10|11|12)[a-h]?\b", re.I),
    re.compile(r"\btable\s+(?:ii|iii|iv)\b", re.I),
    re.compile(r"\bexemplary\s+(?:p2p|p2g|pole-to-pole|pole-to-ground)\b", re.I),
    re.compile(r"\bcase\s+[abc]\b", re.I),
    re.compile(r"\b(?:fault\s+(?:at\s+)?location\s+f[12]|location\s+f[12])\b", re.I),
    re.compile(r"\bt\s*=\s*0\.1\s*s\b|\btbr\s*=\s*(?:8|10|12|15)\s*ms\b", re.I),
    re.compile(r"\brecovery\s+time", re.I),
)


class Embedder(Protocol):
    model_name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class MiniLMEmbedder:
    """CPU-only wrapper around sentence-transformers/all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._load()
        arr = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(arr, dtype=np.float32)


@dataclass
class Index:
    chunks: list[dict[str, Any]]
    embeddings: np.ndarray
    embedder_name: str
    corpus_hash: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_safe_corpus_path(raw_path: str) -> None:
    lowered = raw_path.replace("\\", "/").lower()
    parts = [p for p in lowered.split("/") if p]
    for token in FORBIDDEN_PATH_TOKENS:
        if any(token in part for part in parts):
            raise ValueError(
                "Forbidden path in knowledge manifest "
                f"(evaluation/gold leakage blocked): {raw_path!r}"
            )


def filter_companion_paragraphs(paragraphs: list[str]) -> tuple[list[str], int]:
    """Apply paragraph-level leakage filtering for the companion study."""
    kept: list[str] = []
    dropped = 0
    for para in paragraphs:
        clean = " ".join(para.split()).strip()
        if not clean:
            continue
        if any(pat.search(clean) for pat in COMPANION_LEAKAGE_PATTERNS):
            dropped += 1
            continue
        kept.append(clean)
    return kept, dropped


def chunk_text(
    text: str,
    *,
    doc_id: str,
    title: str,
    url: str,
    page_or_section: str,
    target_words: int = 220,
    overlap_words: int = 30,
    licence: str = "",
) -> list[dict[str, Any]]:
    """Split English prose into deterministic ~180-300 word chunks with overlap."""
    words = text.split()
    if not words:
        return []
    step = max(1, target_words - overlap_words)
    chunks: list[dict[str, Any]] = []
    pos = 0
    idx = 1
    while pos < len(words):
        window = words[pos : pos + target_words]
        chunk_body = " ".join(window).strip()
        if chunk_body:
            # Avoid creating a tiny trailing fragment already covered by overlap
            if chunks and len(window) < 40:
                chunks[-1]["text"] = (
                    f"{chunks[-1]['text']} {' '.join(words[pos + overlap_words :])}".strip()
                )
                chunks[-1]["provenance_hash"] = _sha256_text(
                    f"{doc_id}|{page_or_section}|{chunks[-1]['text']}"
                )
                break
            chunk_id = f"doc:{doc_id}:{page_or_section}:c{idx:02d}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": title,
                    "url": url,
                    "page_or_section": page_or_section,
                    "text": chunk_body,
                    "provenance_hash": _sha256_text(f"{doc_id}|{page_or_section}|{chunk_body}"),
                    "licence": licence,
                }
            )
            idx += 1
        if pos + target_words >= len(words):
            break
        pos += step
    return chunks


class _MDPIArticleParser(HTMLParser):
    """Extract numbered article sections and paragraphs from MDPI HTML full text."""

    def __init__(self) -> None:
        super().__init__()
        self.sections: list[tuple[str, list[str]]] = []
        self._current_heading = "preamble"
        self._current_paras: list[str] = []
        self._in_skip = 0
        self._in_heading = False
        self._in_para = False
        self._para_div_depth = 0
        self._buf: list[str] = []
        self._stopped = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._stopped:
            return
        low = tag.lower()
        if low in {"script", "style", "nav", "header", "footer", "aside", "table"}:
            self._in_skip += 1
            return
        if self._in_skip:
            return
        attr_map = dict(attrs)
        css_class = str(attr_map.get("class") or "")
        if low in {"h2", "h3"}:
            self._in_heading = True
            self._buf = []
        elif low == "p" and not self._in_para:
            self._in_para = True
            self._para_div_depth = 0
            self._buf = []
        elif low == "div":
            if self._in_para and self._para_div_depth > 0:
                self._para_div_depth += 1
            elif not self._in_para and "html-p" in css_class.split():
                self._in_para = True
                self._para_div_depth = 1
                self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._stopped:
            return
        low = tag.lower()
        if low in {"script", "style", "nav", "header", "footer", "aside", "table"}:
            if self._in_skip > 0:
                self._in_skip -= 1
            return
        if self._in_skip:
            return
        if low in {"h2", "h3"} and self._in_heading:
            heading = " ".join("".join(self._buf).split()).strip()
            self._in_heading = False
            self._buf = []
            if heading.lower() in {
                "references",
                "author contributions",
                "funding",
                "conflicts of interest",
            }:
                if self._current_paras:
                    self.sections.append((self._current_heading, self._current_paras))
                    self._current_paras = []
                self._stopped = True
                return
            if re.match(r"^[1-8](?:\.\d+)?\.?\s+", heading):
                if self._current_paras and self._current_heading != "preamble":
                    self.sections.append((self._current_heading, self._current_paras))
                self._current_heading = heading
                self._current_paras = []
        elif low == "p" and self._in_para and self._para_div_depth == 0:
            text = " ".join("".join(self._buf).split()).strip()
            self._in_para = False
            self._buf = []
            if text and self._current_heading != "preamble" and len(text.split()) >= 12:
                self._current_paras.append(text)
        elif low == "div" and self._in_para and self._para_div_depth > 0:
            self._para_div_depth -= 1
            if self._para_div_depth == 0:
                text = " ".join("".join(self._buf).split()).strip()
                self._in_para = False
                self._buf = []
                if text and self._current_heading != "preamble" and len(text.split()) >= 12:
                    self._current_paras.append(text)

    def handle_data(self, data: str) -> None:
        if self._stopped or self._in_skip:
            return
        if self._in_heading or self._in_para:
            self._buf.append(data)

    def finalize(self) -> list[tuple[str, list[str]]]:
        if self._current_paras and self._current_heading != "preamble":
            self.sections.append((self._current_heading, self._current_paras))
            self._current_paras = []
        return self.sections


def _slug_section(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return slug[:36] or "sec"


def _resolve_doc_path(manifest_path: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    rel_manifest = manifest_path.parent / p
    if rel_manifest.exists():
        return rel_manifest
    rel_root = manifest_path.parent.parent / p
    if rel_root.exists():
        return rel_root
    raise FileNotFoundError(f"Knowledge document not found: {raw_path!r}")


def load_allowed_chunks(
    manifest_path: Path,
    *,
    target_words: int = 220,
    overlap_words: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load, verify, leakage-filter, and chunk all permitted corpus documents."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = manifest.get("documents", [])
    if not isinstance(docs, list):
        raise ValueError("Knowledge manifest must contain a 'documents' list")

    all_chunks: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"documents": {}, "total_chunks": 0, "filtered_paragraphs": 0}

    for doc in docs:
        raw_path = str(doc.get("local_path", ""))
        _check_safe_corpus_path(raw_path)
        file_path = _resolve_doc_path(manifest_path, raw_path)

        expected_sha = str(doc.get("sha256", "")).strip().lower()
        actual_sha = _sha256_file(file_path)
        if expected_sha and expected_sha != "unresolved" and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for knowledge file {raw_path!r}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

        doc_id = str(doc["doc_id"])
        title = str(doc["title"])
        url = str(doc["url"])
        licence = str(doc.get("licence", ""))
        apply_companion_filter = bool(doc.get("paragraph_filter_rules"))

        doc_chunks: list[dict[str, Any]] = []
        doc_dropped_paras = 0

        if file_path.suffix.lower() in {".html", ".htm"}:
            html_text = file_path.read_text(encoding="utf-8", errors="replace")
            parser = _MDPIArticleParser()
            parser.feed(html_text)
            for heading, paras in parser.finalize():
                if apply_companion_filter:
                    paras, dropped = filter_companion_paragraphs(paras)
                    doc_dropped_paras += dropped
                combined = "\n".join(paras)
                doc_chunks.extend(
                    chunk_text(
                        combined,
                        doc_id=doc_id,
                        title=title,
                        url=url,
                        page_or_section=_slug_section(heading),
                        target_words=target_words,
                        overlap_words=overlap_words,
                        licence=licence,
                    )
                )
        elif file_path.suffix.lower() == ".pdf":
            import pymupdf

            allowed_pages = doc.get("allowed_pages")
            if not isinstance(allowed_pages, list) or not allowed_pages:
                raise ValueError(f"PDF document {doc_id!r} must specify integer allowed_pages")
            pdf = pymupdf.open(file_path)
            try:
                for pno in allowed_pages:
                    if not isinstance(pno, int) or pno < 1 or pno > len(pdf):
                        raise ValueError(
                            f"Invalid page {pno} for {doc_id!r} (total pages={len(pdf)})"
                        )
                    blocks = pdf[pno - 1].get_text("blocks")
                    # Sort blocks top-to-bottom, left-to-right and keep prose paragraphs
                    blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
                    paras = []
                    for blk in blocks:
                        txt = " ".join(str(blk[4]).split()).strip()
                        # De-hyphenate common PDF line breaks
                        txt = re.sub(r"([a-zA-Z])-\s+([a-zA-Z])", r"\1\2", txt)
                        if len(txt.split()) >= 6:
                            paras.append(txt)
                    if apply_companion_filter:
                        paras, dropped = filter_companion_paragraphs(paras)
                        doc_dropped_paras += dropped
                    combined = " ".join(paras).strip()
                    if combined:
                        doc_chunks.extend(
                            chunk_text(
                                combined,
                                doc_id=doc_id,
                                title=title,
                                url=url,
                                page_or_section=f"p{pno}",
                                target_words=target_words,
                                overlap_words=overlap_words,
                                licence=licence,
                            )
                        )
            finally:
                pdf.close()
        else:
            raise ValueError(f"Unsupported knowledge document format: {file_path.suffix}")

        all_chunks.extend(doc_chunks)
        audit["documents"][doc_id] = {
            "chunks": len(doc_chunks),
            "filtered_paragraphs": doc_dropped_paras,
            "sha256": actual_sha,
        }
        audit["filtered_paragraphs"] += doc_dropped_paras

    audit["total_chunks"] = len(all_chunks)
    return all_chunks, audit


def _compute_corpus_hash(chunks: list[dict[str, Any]]) -> str:
    payload = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "provenance_hash": c.get("provenance_hash", ""),
        }
        for c in chunks
    ]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_index(
    chunks: list[dict[str, Any]],
    embedder: Embedder,
    cache_path: Path | None = None,
) -> Index:
    """Build or load a hash-validated embedding index over chunks."""
    embedder_name = getattr(embedder, "model_name", type(embedder).__name__)
    corpus_hash = _compute_corpus_hash(chunks)

    if not chunks:
        return Index(
            chunks=[],
            embeddings=np.zeros((0, 0), dtype=np.float32),
            embedder_name=embedder_name,
            corpus_hash=corpus_hash,
        )

    if cache_path is not None:
        cache_path = Path(cache_path)
        meta_path = cache_path.with_suffix(".meta.json")
        if cache_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("corpus_hash") == corpus_hash
                    and meta.get("embedder_name") == embedder_name
                    and meta.get("chunk_count") == len(chunks)
                ):
                    loaded = np.load(cache_path)
                    embeddings = np.asarray(loaded["embeddings"], dtype=np.float32)
                    if embeddings.shape[0] == len(chunks):
                        return Index(
                            chunks=list(chunks),
                            embeddings=embeddings,
                            embedder_name=embedder_name,
                            corpus_hash=corpus_hash,
                        )
            except Exception:
                # Corrupted cache -> rebuild deterministically
                pass

    texts = [str(c["text"]) for c in chunks]
    embeddings = np.asarray(embedder.encode(texts), dtype=np.float32)

    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, embeddings=embeddings)
        meta_path = cache_path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "corpus_hash": corpus_hash,
                    "embedder_name": embedder_name,
                    "chunk_count": len(chunks),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return Index(
        chunks=list(chunks),
        embeddings=embeddings,
        embedder_name=embedder_name,
        corpus_hash=corpus_hash,
    )


def retrieve(
    index: Index,
    question: str,
    embedder: Embedder,
    k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks by exact cosine similarity with deterministic tie-breaking."""
    if not index.chunks or index.embeddings.size == 0 or not question or not question.strip():
        return []
    if k <= 0:
        return []

    q_vec = np.asarray(embedder.encode([question.strip()]), dtype=np.float32)
    if q_vec.ndim == 1:
        q_vec = q_vec.reshape(1, -1)

    sims = cosine_similarity(q_vec, index.embeddings)[0]
    scored: list[tuple[float, str, int]] = [
        (float(sims[i]), str(index.chunks[i]["chunk_id"]), i) for i in range(len(index.chunks))
    ]
    # Deterministic tie-breaking: highest rounded cosine score, then chunk_id ascending
    scored.sort(key=lambda item: (-round(item[0], 8), item[1]))

    results: list[dict[str, Any]] = []
    for score, _cid, idx in scored[:k]:
        chunk = dict(index.chunks[idx])
        chunk["score"] = round(score, 6)
        results.append(chunk)
    return results


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build MiniLM index and run a smoke retrieval.")
    parser.add_argument("--manifest", type=Path, default=Path("knowledge/manifest.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/local/corpus_embeddings.npz"))
    parser.add_argument(
        "--question",
        type=str,
        default=(
            "Why do hybrid MMCs combine half-bridge and full-bridge submodules "
            "for DC fault handling?"
        ),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    chunks, audit = load_allowed_chunks(args.manifest)
    t_load = time.perf_counter() - t0
    embedder = MiniLMEmbedder()

    t1 = time.perf_counter()
    index = build_index(chunks, embedder, cache_path=args.cache)
    t_index = time.perf_counter() - t1

    t2 = time.perf_counter()
    hits = retrieve(index, args.question, embedder, k=3)
    t_query = time.perf_counter() - t2

    print(f"Loaded {audit['total_chunks']} chunks in {t_load:.2f}s | audit={audit}")
    print(f"Built/loaded MiniLM index in {t_index:.2f}s | corpus_hash={index.corpus_hash[:16]}...")
    print(f"Query latency: {t_query:.3f}s | Top-3 hits for: {args.question!r}")
    for rank, hit in enumerate(hits, start=1):
        print(
            f"  [{rank}] {hit['chunk_id']} | score={hit['score']:.4f} | "
            f"{hit['doc_id']} ({hit['page_or_section']}): {hit['text'][:180]}..."
        )


if __name__ == "__main__":
    _cli()
