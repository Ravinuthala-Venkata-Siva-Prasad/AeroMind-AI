from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from aeromind.core.config import settings
from aeromind.schemas.rag import RAGQueryRequest


DISCLAIMER = (
    "Historical-record search and summarization only. This is not approved "
    "maintenance data, a maintenance instruction, an airworthiness decision, "
    "or authorization to return an aircraft to service."
)

TOKEN_PATTERN = re.compile(r"[a-z]+(?:-[a-z]+)?|\d+(?:\.\d+)?", re.I)
RECORD_ID_PATTERN = re.compile(r"\[Record ID:\s*([^\]]+)\]", re.I)
STOPWORDS = {
    "which", "what", "where", "when", "who", "historical", "maintenance",
    "records", "record", "describe", "describes", "report", "reports",
    "find", "show", "list", "identify", "the", "a", "an", "of", "for",
    "to", "in", "on", "with", "that", "are", "is", "do", "does", "any", "all",
}


def tokenize_for_bm25(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(str(text or "").lower())


def expand_bm25_query(query: str) -> list[str]:
    lower = query.lower()
    tokens = [t for t in tokenize_for_bm25(query) if t not in STOPWORDS]
    expanded = list(tokens)
    if "oil" in lower and any(x in lower for x in ("leak", "leaks", "leaking", "leakage")):
        expanded += ["oil", "leak", "leaks", "leaking", "leakage", "seep", "seeping", "seepage", "crankcase", "gasket", "rocker", "return", "line"]
    if any(x in lower for x in ("overtemperature", "over temp", "overheat", "overheating", "temperature")):
        expanded += ["over", "temp", "overtemp", "overtemperature", "overheat", "overheating", "hot", "high", "temperature", "cht", "cylinder", "head"]
    if any(x in lower for x in ("spark", "plug", "foul")):
        expanded += ["spark", "plug", "plugs", "foul", "fouled", "fouling", "lower", "cylinder"]
    return expanded


class RAGService:
    """Lazy-loaded port of the verified Notebook 07 weighted Hybrid RAG flow."""
    def __init__(self):
        self._loaded = False
        self._index = None
        self._metadata: pd.DataFrame | None = None
        self._embedding_model = None
        self._bm25 = None
        self._reranker = None
        self._groq = None
        self._config: dict = {}
        self._reranker_device = "not loaded"
        self._faiss = None
        self._bm25_class = None
        self._sentence_transformer_class = None
        self._cross_encoder_class = None
        self._groq_class = None
        self._torch = None

    def _paths(self) -> dict[str, Path]:
        return {
            "faiss_index": settings.faiss_index_file,
            "metadata": settings.rag_metadata_file,
            "hybrid_config": settings.hybrid_config_file,
        }

    def status(self) -> dict:
        paths = self._paths()
        artifacts_ready = all(p.exists() for p in paths.values())
        return {
            "module": "End-to-End Hybrid RAG",
            "ready": artifacts_ready and bool(settings.GROQ_API_KEY),
            "models_loaded": self._loaded,
            "groq_api_key_configured": bool(settings.GROQ_API_KEY),
            "reranker_device": self._reranker_device,
            "artifacts": {name: str(path) for name, path in paths.items()},
            "note": "Answers summarize historical MaintNet records only; not approved maintenance guidance.",
        }

    def _load(self) -> None:
        if self._loaded:
            return
        paths = self._paths()
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise RuntimeError("Missing Hybrid RAG artifacts: " + ", ".join(missing))
        if not settings.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not configured. Add it to the project .env file.")

        # Heavy model/runtime dependencies are imported lazily so health routes and
        # API documentation remain available even before model packages are loaded.
        try:
            import faiss
            import torch
            from groq import Groq
            from rank_bm25 import BM25Okapi
            from sentence_transformers import CrossEncoder, SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(f"A RAG dependency is not installed: {exc}. Run `uv sync`.") from exc

        metadata = pd.read_csv(paths["metadata"], dtype={"record_id": str}).fillna("")
        required = {"record_id", "problem_text", "action_text", "document_text"}
        absent = required - set(metadata.columns)
        if absent:
            raise RuntimeError(f"RAG metadata is missing columns: {sorted(absent)}")

        index = faiss.read_index(str(paths["faiss_index"]))
        if index.ntotal != len(metadata):
            raise RuntimeError(f"FAISS vectors ({index.ntotal}) do not match metadata rows ({len(metadata)}).")

        with paths["hybrid_config"].open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        embedding_name = config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        embedding = SentenceTransformer(embedding_name)
        dimension = embedding.get_sentence_embedding_dimension()
        if index.d != dimension:
            raise RuntimeError(f"Embedding dimension mismatch: FAISS={index.d}, model={dimension}.")

        corpus_text = metadata["problem_text"].astype(str) + " " + metadata["action_text"].astype(str)
        corpus = [tokenize_for_bm25(text) for text in corpus_text]
        if not any(corpus):
            raise RuntimeError("BM25 corpus is empty.")
        bm25 = BM25Okapi(corpus)

        reranker = None
        reranker_name = config.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        preferred_device = "cuda" if torch.cuda.is_available() else "cpu"
        if config.get("reranker_enabled", True):
            try:
                reranker = CrossEncoder(reranker_name, device=preferred_device)
                self._reranker_device = preferred_device
            except Exception:
                reranker = CrossEncoder(reranker_name, device="cpu")
                self._reranker_device = "cpu"
        else:
            self._reranker_device = "disabled"

        self._faiss = faiss
        self._bm25_class = BM25Okapi
        self._sentence_transformer_class = SentenceTransformer
        self._cross_encoder_class = CrossEncoder
        self._groq_class = Groq
        self._torch = torch
        self._index = index
        self._metadata = metadata
        self._embedding_model = embedding
        self._bm25 = bm25
        self._reranker = reranker
        self._config = config
        self._groq = Groq(api_key=settings.GROQ_API_KEY)
        self._loaded = True

    def _faiss_retrieve(self, query: str, top_k: int) -> list[dict]:
        assert self._index is not None and self._metadata is not None and self._embedding_model is not None
        vector = self._embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, indices = self._index.search(vector, min(top_k, self._index.ntotal))
        rows = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self._metadata.iloc[int(idx)]
            rows.append(self._row_dict(row, float(score), "faiss_score"))
        return rows

    def _bm25_retrieve(self, query: str, top_k: int) -> list[dict]:
        assert self._bm25 is not None and self._metadata is not None
        scores = np.asarray(self._bm25.get_scores(expand_bm25_query(query)), dtype=float)
        valid = np.where(scores > 0)[0]
        if len(valid) == 0:
            return []
        ranked = valid[np.argsort(-scores[valid], kind="stable")][:top_k]
        return [self._row_dict(self._metadata.iloc[int(idx)], float(scores[idx]), "bm25_score") for idx in ranked]

    @staticmethod
    def _row_dict(row, score: float, score_name: str) -> dict:
        return {
            "record_id": str(row["record_id"]),
            score_name: score,
            "problem_text": str(row.get("problem_text", "")),
            "action_text": str(row.get("action_text", "")),
            "source_text": str(row.get("source_text", "")),
            "document_text": str(row.get("document_text", "")),
        }

    def _retrieve(self, query: str, top_k: int) -> list[dict]:
        candidate_k = int(self._config.get("candidate_k", 30))
        dense = self._faiss_retrieve(query, candidate_k)
        lexical = self._bm25_retrieve(query, candidate_k)
        rrf_k = int(self._config.get("rrf_k", 60))
        dense_weight = float(self._config.get("faiss_weight", 1.0))
        lexical_weight = float(self._config.get("bm25_weight", 1.5))
        scores: dict[str, float] = {}
        lookup: dict[str, dict] = {}
        for weight, rows in ((dense_weight, dense), (lexical_weight, lexical)):
            for rank, row in enumerate(rows, start=1):
                rid = row["record_id"]
                scores[rid] = scores.get(rid, 0.0) + weight / (rrf_k + rank)
                lookup[rid] = row
        fused = sorted(scores, key=lambda rid: scores[rid], reverse=True)[:candidate_k]
        candidates = []
        for rid in fused:
            row = dict(lookup[rid])
            row["rrf_score"] = float(scores[rid])
            candidates.append(row)
        candidates = [r for r in candidates if r.get("document_text", "").strip()]
        if not candidates:
            return []

        if self._reranker is not None:
            pairs = [[query, r["document_text"]] for r in candidates]
            rerank_scores = self._reranker.predict(pairs, batch_size=8, show_progress_bar=False)
            for row, score in zip(candidates, rerank_scores):
                row["reranker_score"] = float(score)
            candidates.sort(key=lambda row: row["reranker_score"], reverse=True)
        else:
            for row in candidates:
                row["reranker_score"] = row["rrf_score"]
            candidates.sort(key=lambda row: row["rrf_score"], reverse=True)

        seen = set()
        final = []
        for row in candidates:
            if row["record_id"] not in seen:
                seen.add(row["record_id"])
                final.append(row)
            if len(final) >= top_k:
                break
        return final

    @staticmethod
    def _source_context(rows: list[dict]) -> str:
        parts = []
        for row in rows:
            parts.append(
                f"[RECORD_ID: {row['record_id']}]\n"
                f"Problem/complaint: {row.get('problem_text') or 'Not recorded'}\n"
                f"Action/correction: {row.get('action_text') or 'Not recorded'}\n"
                f"Additional source text: {row.get('source_text') or 'Not recorded'}"
            )
        return "\n\n".join(parts)

    def query(self, payload: RAGQueryRequest) -> dict:
        self._load()
        query = payload.question.strip()
        if not query:
            raise ValueError("Question cannot be empty.")
        rows = self._retrieve(query, payload.top_k)
        if not rows:
            return {
                "question": query,
                "answer": "No matching historical maintenance records were retrieved. Try a question about an issue described in the MaintNet dataset.",
                "sources": [],
                "citation_integrity_pass": True,
                "disclaimer": DISCLAIMER,
            }

        context = self._source_context(rows)
        prompt = f"""You summarize historical aviation maintenance records. Answer the user's question using ONLY the records below. Do not add facts, causes, measurements, inspections, or repair steps that are not explicitly present. Distinguish recorded facts from cautious summaries. If the records do not answer the question, say so. Cite every record-specific statement with its exact ID in this format: [Record ID: 123456]. Do not present the answer as approved maintenance instructions. Do not make airworthiness decisions or recommend returning an aircraft to service. Do not claim these retrieved records represent every occurrence in the dataset.\n\nUser question:\n{query}\n\nRetrieved historical maintenance records:\n{context}\n\nWrite a concise answer with a short summary, relevant examples with exact citations, and limitations when evidence is incomplete."""
        try:
            response = self._groq.chat.completions.create(
                model=settings.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": "Use only supplied historical maintenance records. Never invent facts or record IDs."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=1200,
            )
            answer = response.choices[0].message.content or ""
        except Exception as exc:
            raise RuntimeError(f"Groq answer generation failed: {exc}") from exc

        cited = [value.strip() for value in RECORD_ID_PATTERN.findall(answer)]
        retrieved_ids = {row["record_id"] for row in rows}
        invalid = set(cited) - retrieved_ids
        citation_pass = bool(cited) and not invalid
        return {
            "question": query,
            "answer": answer,
            "sources": [
                {
                    "record_id": row["record_id"],
                    "score": row.get("reranker_score", row.get("rrf_score")),
                    "problem_text": row.get("problem_text", ""),
                    "action_text": row.get("action_text", ""),
                }
                for row in rows
            ],
            "citation_integrity_pass": citation_pass,
            "disclaimer": DISCLAIMER,
        }


rag_service = RAGService()
