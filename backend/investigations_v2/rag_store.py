"""
Local FAISS RAG Index over:
1. Reviewed cases stored in PostgreSQL `CENTRAL.review_case_memory` (no raw PII)
2. Markdown fraud-typology documents in `backend/data/fraud_typologies/`
Backed by `faiss.IndexFlatIP` on L2-normalized TF-IDF dense vectors (fully local, offline-safe).
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from adsl_core.db import get_conn

TYPOLOGIES_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "fraud_typologies")
)


class LocalFaissRAGIndex:
    """Thread-safe local FAISS inner-product index over typology docs & reviewed cases."""

    def __init__(self, typologies_dir: str = TYPOLOGIES_DIR):
        self.typologies_dir = typologies_dir
        self._lock = threading.RLock()
        self._docs: List[Dict[str, Any]] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._index: Optional[faiss.IndexFlatIP] = None

    def _load_typology_docs(self) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []
        if not os.path.isdir(self.typologies_dir):
            return docs
        for fname in sorted(os.listdir(self.typologies_dir)):
            if not (fname.endswith(".md") or fname.endswith(".txt")):
                continue
            fpath = os.path.join(self.typologies_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read().strip()
            first_line = content.splitlines()[0].lstrip("# ").strip() if content else fname
            docs.append(
                {
                    "doc_id": f"typology:{fname}",
                    "doc_type": "TYPOLOGY",
                    "case_id": None,
                    "title": first_line,
                    "text": content,
                    "snippet": content[:320],
                    "metadata": {"filename": fname},
                }
            )
        return docs

    def _load_reviewed_cases(self) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []
        try:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT memory_id, case_id, primary_bank, reviewer_label,
                               reviewer_comment, summary_text, policy_action, predicted_role
                        FROM review_case_memory
                        ORDER BY updated_at DESC
                        LIMIT 400
                        """
                    )
                    for r in cur.fetchall():
                        mem_id, case_id, bank, label, comment, summary, pol_act, role = r
                        full_text = (
                            f"Case {case_id} | Bank {bank} | ReviewerLabel {label} | Role {role} | "
                            f"PolicyAction {pol_act} | Comment: {comment} | {summary}"
                        )
                        docs.append(
                            {
                                "doc_id": f"case:{case_id}",
                                "doc_type": "REVIEWED_CASE",
                                "case_id": str(case_id),
                                "title": f"{case_id} ({bank} {label})",
                                "text": full_text,
                                "snippet": full_text[:320],
                                "metadata": {
                                    "memory_id": mem_id,
                                    "bank": bank,
                                    "reviewer_label": label,
                                    "policy_action": pol_act,
                                    "predicted_role": role,
                                },
                            }
                        )
        except Exception:
            pass
        return docs

    def refresh(self) -> int:
        docs = self._load_typology_docs() + self._load_reviewed_cases()
        if not docs:
            with self._lock:
                self._docs = []
                self._vectorizer = None
                self._index = None
            return 0

        corpus = [d["text"] for d in docs]
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=384, lowercase=True, stop_words="english")
        mat = vec.fit_transform(corpus).astype(np.float32).toarray()
        faiss.normalize_L2(mat)
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)

        with self._lock:
            self._docs = docs
            self._vectorizer = vec
            self._index = index
        return len(docs)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        exclude_case_id: Optional[str] = None,
        refresh_first: bool = True,
    ) -> List[Dict[str, Any]]:
        if refresh_first or self._index is None:
            self.refresh()

        with self._lock:
            if not self._docs or self._index is None or self._vectorizer is None:
                return []
            q_mat = self._vectorizer.transform([query]).astype(np.float32).toarray()
            norm = float(np.linalg.norm(q_mat))
            if norm > 0.0:
                faiss.normalize_L2(q_mat)
            k = min(len(self._docs), max(top_k * 2, top_k + 3))
            scores, indices = self._index.search(q_mat, k)

            results: List[Dict[str, Any]] = []
            for sc, idx in zip(scores[0].tolist(), indices[0].tolist()):
                if idx < 0 or idx >= len(self._docs):
                    continue
                doc = self._docs[idx]
                if exclude_case_id and doc.get("case_id") == exclude_case_id:
                    continue
                results.append(
                    {
                        "doc_id": doc["doc_id"],
                        "doc_type": doc["doc_type"],
                        "case_id": doc["case_id"],
                        "title": doc["title"],
                        "snippet": doc["snippet"],
                        "score": round(max(0.0, float(sc)), 4),
                        "metadata": doc["metadata"],
                    }
                )
                if len(results) >= top_k:
                    break
            return results


GLOBAL_RAG_INDEX = LocalFaissRAGIndex()
