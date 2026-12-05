"""Contextual RAG & Authentic SEC EDGAR Precedent Engine (BM25 + ChromaDB optional backend)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from app.config import settings
from app.services.legal_knowledge_base import load_legal_precedents
from app.services.pdf_processor import redact_pii


WORD_RE = re.compile(r"[a-z0-9]+")

# Domain-tuned English + legal boilerplate stopwords so BM25 ranks substantive legal terms
LEGAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "by",
        "for", "from", "had", "has", "have", "her", "here", "herein", "hereof",
        "hereto", "hereunder", "his", "if", "in", "into", "is", "it", "its",
        "may", "no", "not", "of", "on", "or", "other", "our", "out", "over",
        "shall", "should", "such", "that", "the", "their", "them", "then",
        "there", "thereof", "these", "they", "this", "those", "through", "to",
        "under", "upon", "was", "we", "were", "which", "who", "will", "with",
        "within", "without", "would", "each", "either", "party", "parties",
        "agreement", "section", "clause",
    }
)


def _tokenize_terms(text: str) -> Counter[str]:
    tokens = [
        tok
        for tok in WORD_RE.findall((text or "").lower())
        if len(tok) > 1 and tok not in LEGAL_STOPWORDS
    ]
    if not tokens:
        # Fallback to unfiltered tokens if query contained only stopwords
        tokens = WORD_RE.findall((text or "").lower())
    return Counter(tokens)


def _build_bm25_stats(items: list[dict[str, Any]]) -> tuple[dict[str, float], float]:
    """Compute IDF table and average document length for Okapi BM25."""
    n_docs = len(items)
    if n_docs == 0:
        return {}, 1.0
    df: Counter[str] = Counter()
    total_len = 0
    for item in items:
        tf: Counter[str] = item["tf"]
        total_len += sum(tf.values())
        for term in tf.keys():
            df[term] += 1
    avgdl = max(1.0, total_len / n_docs)
    idf: dict[str, float] = {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }
    return idf, avgdl


def _bm25_score(
    query_tf: Counter[str],
    doc_tf: Counter[str],
    idf: dict[str, float],
    avgdl: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    if not query_tf or not doc_tf:
        return 0.0
    doc_len = sum(doc_tf.values())
    if doc_len == 0:
        return 0.0
    score = 0.0
    for term, q_freq in query_tf.items():
        tf = doc_tf.get(term, 0)
        if tf == 0:
            continue
        term_idf = idf.get(term, 0.25)
        denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
        score += q_freq * term_idf * ((tf * (k1 + 1.0)) / denom)
    return score


def chunk_section_text(
    section_number: str,
    title: str,
    text: str,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """Slide a 600-character window with 100-character overlap and prepend section metadata."""
    clean_text = redact_pii(text or "").strip()
    if not clean_text:
        return []

    step = max(1, chunk_size - overlap)
    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 0
    while start < len(clean_text):
        piece = clean_text[start : start + chunk_size].strip()
        if piece:
            tagged = f"[Section {section_number}: {title}] {piece}"
            chunks.append(
                {
                    "chunk_index": idx,
                    "section_number": str(section_number),
                    "title": title,
                    "text": tagged,
                }
            )
            idx += 1
        if start + chunk_size >= len(clean_text):
            break
        start += step
    return chunks


class RAGEngine:
    """Contextual RAG engine using Okapi BM25 with optional persistent ChromaDB backend."""

    def __init__(self) -> None:
        self._chroma_client: Any = None
        self._use_chroma = False
        self._memory_collections: dict[str, list[dict[str, Any]]] = {}
        self._bm25_stats: dict[str, tuple[dict[str, float], float]] = {}
        self._kb_indexed = False
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import chromadb  # type: ignore

            self._chroma_client = chromadb.PersistentClient(
                path=settings.CHROMA_PERSIST_DIR
            )
            self._use_chroma = True
        except Exception:
            self._chroma_client = None
            self._use_chroma = False

    @property
    def backend_name(self) -> str:
        return "chromadb" if self._use_chroma else "bm25-okapi-hybrid"

    def _collection_name(self, contract_id: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", contract_id)
        return f"contract_{safe}"[:63]

    def has_contract_index(self, contract_id: str) -> bool:
        return self._collection_name(contract_id) in self._memory_collections

    def index_contract(
        self, contract_id: str, sections: list[dict[str, Any]]
    ) -> int:
        """Chunk sections (600 chars / 100 overlap), redact PII, and index into BM25 + optional ChromaDB."""
        all_chunks: list[dict[str, Any]] = []
        for sec in sections:
            sec_num = str(sec.get("section_number", "1"))
            sec_title = str(sec.get("title", "Clause"))
            sec_text = str(sec.get("text", ""))
            page_num = int(sec.get("page_number", 1) or 1)
            for ch in chunk_section_text(sec_num, sec_title, sec_text):
                ch["page_number"] = page_num
                all_chunks.append(ch)

        if not all_chunks:
            return 0

        col_name = self._collection_name(contract_id)

        if self._use_chroma and self._chroma_client is not None:
            try:
                try:
                    self._chroma_client.delete_collection(name=col_name)
                except Exception:
                    pass
                col = self._chroma_client.get_or_create_collection(name=col_name)
                col.add(
                    ids=[f"{contract_id}_{i}" for i in range(len(all_chunks))],
                    documents=[c["text"] for c in all_chunks],
                    metadatas=[
                        {
                            "contract_id": contract_id,
                            "section_number": c["section_number"],
                            "title": c["title"],
                            "page_number": c["page_number"],
                        }
                        for c in all_chunks
                    ],
                )
            except Exception:
                self._use_chroma = False

        items = [
            {
                "id": f"{contract_id}_{i}",
                "text": c["text"],
                "metadata": {
                    "contract_id": contract_id,
                    "section_number": c["section_number"],
                    "title": c["title"],
                    "page_number": c["page_number"],
                },
                "tf": _tokenize_terms(c["text"]),
            }
            for i, c in enumerate(all_chunks)
        ]
        self._memory_collections[col_name] = items
        self._bm25_stats[col_name] = _build_bm25_stats(items)
        return len(all_chunks)

    def query_similar(
        self, contract_id: str, query: str, n_results: int = 4
    ) -> list[dict[str, Any]]:
        """Retrieve top matching contextual passages from the target contract using BM25 or ChromaDB."""
        col_name = self._collection_name(contract_id)
        if self._use_chroma and self._chroma_client is not None:
            try:
                col = self._chroma_client.get_collection(name=col_name)
                res = col.query(query_texts=[query], n_results=n_results)
                docs = (res.get("documents") or [[]])[0]
                metas = (res.get("metadatas") or [[]])[0]
                dists = (res.get("distances") or [[]])[0]
                out = []
                for idx, doc in enumerate(docs):
                    meta = metas[idx] if idx < len(metas) else {}
                    dist = dists[idx] if idx < len(dists) else 0.5
                    out.append(
                        {
                            "text": doc,
                            "section_number": meta.get("section_number", ""),
                            "title": meta.get("title", ""),
                            "page_number": meta.get("page_number", 1),
                            "score": round(max(0.0, 1.0 - float(dist)), 4),
                        }
                    )
                if out:
                    return out
            except Exception:
                pass

        items = self._memory_collections.get(col_name, [])
        if not items:
            return []
        idf, avgdl = self._bm25_stats.get(col_name, ({}, 1.0))
        q_tf = _tokenize_terms(query)
        scored = [
            (_bm25_score(q_tf, item["tf"], idf, avgdl), item)
            for item in items
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        max_s = scored[0][0] if scored and scored[0][0] > 0 else 1.0
        return [
            {
                "text": item["text"],
                "section_number": item["metadata"].get("section_number", ""),
                "title": item["metadata"].get("title", ""),
                "page_number": item["metadata"].get("page_number", 1),
                "score": round(sim / max_s, 4) if sim > 0 else 0.0,
            }
            for sim, item in scored[:n_results]
        ]

    def delete_contract_index(self, contract_id: str) -> bool:
        """Purge contract embeddings from ChromaDB and in-memory BM25 store."""
        col_name = self._collection_name(contract_id)
        removed = False
        if self._use_chroma and self._chroma_client is not None:
            try:
                self._chroma_client.delete_collection(name=col_name)
                removed = True
            except Exception:
                pass
        if col_name in self._memory_collections:
            del self._memory_collections[col_name]
            self._bm25_stats.pop(col_name, None)
            removed = True
        return removed

    def index_knowledge_base(self) -> int:
        """Load and index all 2,000 authentic SEC EDGAR / LexGLUE LEDGAR legal precedents."""
        if self._kb_indexed and "legal_precedents" in self._memory_collections:
            return len(self._memory_collections["legal_precedents"])

        precedents = load_legal_precedents()
        if not precedents:
            return 0

        if self._use_chroma and self._chroma_client is not None:
            try:
                col = self._chroma_client.get_or_create_collection(
                    name="legal_precedents"
                )
                if col.count() < len(precedents):
                    for start in range(0, len(precedents), 250):
                        batch = precedents[start : start + 250]
                        col.upsert(
                            ids=[p["id"] for p in batch],
                            documents=[p["text"] for p in batch],
                            metadatas=[
                                {
                                    "category": p["category"],
                                    "source": "SEC EDGAR / LexGLUE LEDGAR",
                                    "risk_orientation": p.get("risk_orientation", ""),
                                }
                                for p in batch
                            ],
                        )
            except Exception:
                self._use_chroma = False

        items = [
            {
                "id": p["id"],
                "text": p["text"],
                "metadata": {
                    "category": p["category"],
                    "source": "SEC EDGAR / LexGLUE LEDGAR",
                    "risk_orientation": p.get("risk_orientation", ""),
                },
                # Weight category name 2x so category-aligned clauses rank cleanly
                "tf": _tokenize_terms(f"{p['category']} {p['category']} {p['text']}"),
            }
            for p in precedents
        ]
        self._memory_collections["legal_precedents"] = items
        self._bm25_stats["legal_precedents"] = _build_bm25_stats(items)
        self._kb_indexed = True
        return len(precedents)

    def query_knowledge_base(
        self, query: str, n_results: int = 2
    ) -> list[dict[str, Any]]:
        """Retrieve relevant authentic SEC EDGAR / LexGLUE LEDGAR precedent clauses via BM25."""
        if not self._kb_indexed:
            self.index_knowledge_base()

        if self._use_chroma and self._chroma_client is not None:
            try:
                col = self._chroma_client.get_collection(name="legal_precedents")
                res = col.query(query_texts=[query], n_results=n_results)
                docs = (res.get("documents") or [[]])[0]
                metas = (res.get("metadatas") or [[]])[0]
                dists = (res.get("distances") or [[]])[0]
                out = []
                for idx, doc in enumerate(docs):
                    meta = metas[idx] if idx < len(metas) else {}
                    dist = dists[idx] if idx < len(dists) else 0.4
                    out.append(
                        {
                            "text": doc,
                            "category": meta.get("category", "General"),
                            "source": "SEC EDGAR / LexGLUE LEDGAR",
                            "risk_orientation": meta.get("risk_orientation", ""),
                            "score": round(max(0.0, 1.0 - float(dist)), 4),
                        }
                    )
                if out:
                    return out
            except Exception:
                pass

        items = self._memory_collections.get("legal_precedents", [])
        if not items:
            return []
        idf, avgdl = self._bm25_stats.get("legal_precedents", ({}, 1.0))
        q_tf = _tokenize_terms(query)
        scored = [
            (_bm25_score(q_tf, item["tf"], idf, avgdl), item)
            for item in items
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        max_s = scored[0][0] if scored and scored[0][0] > 0 else 1.0
        return [
            {
                "id": item["id"],
                "text": item["text"],
                "category": item["metadata"].get("category", "General"),
                "source": "SEC EDGAR / LexGLUE LEDGAR",
                "risk_orientation": item["metadata"].get("risk_orientation", ""),
                "score": round(sim / max_s, 4) if sim > 0 else 0.0,
            }
            for sim, item in scored[:n_results]
        ]


rag_engine = RAGEngine()
