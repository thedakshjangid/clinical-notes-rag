"""Section chunking, a Chroma vector index, BM25, and hybrid retrieval.

No pretrained embedding model could be downloaded in the build environment,
so dense vectors come from TF-IDF + truncated SVD (LSA) fitted on the
de-identified corpus. The Embedder class is the only thing to swap for a
real sentence-embedding model.
"""
from __future__ import annotations

import re

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

SECTION = re.compile(r"^([A-Z][A-Z \-]+):\n(.*?)(?=\n\n|\Z)", re.S | re.M)
TOKEN = re.compile(r"pt-[0-9a-f]{6}|[a-z0-9]+(?:\.[0-9]+)?")
PID = re.compile(r"\bPT-[0-9A-F]{6}\b")

# Hand-written clinical synonym map used for query expansion. A real
# embedding model would cover this; it is kept small and explicit here.
SYNONYMS = {
    "blood thinner": "anticoagulant thromboprophylaxis enoxaparin apixaban aspirin rivaroxaban",
    "thinner": "thromboprophylaxis",
    "painkiller": "pain relief paracetamol tramadol etoricoxib analgesic",
    "pain": "pain relief",
    "operation": "procedure underwent",
    "surgery": "procedure underwent post-op",
    "kidney": "creatinine serum",
    "kidneys": "creatinine serum",
    "allergic": "allergies allergy",
    "react": "allergies",
    "blood count": "haemoglobin",
    "hemoglobin": "haemoglobin",
    "wrong with": "diagnosis",
    "admitted for": "diagnosis",
    "other conditions": "background diagnosis",
    "follow up": "follow-up review",
    "come back": "follow-up review",
}


STOPWORDS = {"a", "an", "the", "of", "on", "in", "for", "to", "and", "or", "with", "was", "is",
             "are", "were", "be", "what", "which", "how", "did", "does", "do", "have", "has",
             "any", "at", "by", "from", "this", "that", "it", "his", "her", "their", "s"}


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def expand(query: str) -> str:
    q = query.lower()
    extra = [v for k, v in SYNONYMS.items() if k in q]
    return query + (" " + " ".join(extra) if extra else "")


def chunk_note(clean_text: str, patient_id: str, note_id: str) -> list[dict]:
    chunks = []
    for m in SECTION.finditer(clean_text):
        section, body = m[1].strip(), m[2].strip()
        chunks.append({
            "id": f"{note_id}:{section}",
            "text": f"[{patient_id}] {section}: {body}",
            "meta": {"patient_id": patient_id, "note_id": note_id, "section": section},
        })
    return chunks


class Embedder:
    def __init__(self, dims: int = 128, seed: int = 0):
        self.tfidf = TfidfVectorizer(tokenizer=content_tokens, token_pattern=None, ngram_range=(1, 2),
                                     sublinear_tf=True, min_df=1)
        self.svd = TruncatedSVD(n_components=dims, random_state=seed)

    def fit(self, texts):
        self.svd.fit(self.tfidf.fit_transform(texts))
        return self

    def __call__(self, texts):
        v = self.svd.transform(self.tfidf.transform(texts))
        return (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)).tolist()


class Index:
    def __init__(self, chunks: list[dict], path: str | None = None, dims: int = 128):
        self.chunks = chunks
        self.by_id = {c["id"]: c for c in chunks}
        texts = [c["text"] for c in chunks]
        self.embed = Embedder(dims=min(dims, len(chunks) - 1)).fit(texts)
        client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        try:
            client.delete_collection("notes")
        except Exception:
            pass
        self.col = client.create_collection("notes", metadata={"hnsw:space": "cosine"})
        vecs = self.embed(texts)
        for i in range(0, len(chunks), 1000):
            part = chunks[i:i + 1000]
            self.col.add(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                         embeddings=vecs[i:i + 1000], metadatas=[c["meta"] for c in part])
        self.ids = [c["id"] for c in chunks]
        self.bm25 = BM25Okapi([content_tokens(t) for t in texts])

    def dense(self, query: str, k: int = 5, patient_id: str | None = None):
        where = {"patient_id": patient_id} if patient_id else None
        res = self.col.query(query_embeddings=self.embed([query]), n_results=k, where=where)
        return list(zip(res["ids"][0], [1 - d for d in res["distances"][0]]))

    def sparse(self, query: str, k: int = 5, patient_id: str | None = None):
        scores = self.bm25.get_scores(content_tokens(query))
        order = np.argsort(-scores)
        out = []
        for j in order:
            if scores[j] <= 0:  # zero-score docs have no evidence; don't let ties rank them
                break
            cid = self.ids[j]
            if patient_id and self.by_id[cid]["meta"]["patient_id"] != patient_id:
                continue
            out.append((cid, float(scores[j])))
            if len(out) == k:
                break
        return out

    def hybrid(self, query: str, k: int = 5, patient_id: str | None = None, rrf_k: int = 60):
        fused: dict[str, float] = {}
        for ranked in (self.sparse(query, 20, patient_id), self.dense(query, 20, patient_id)):
            for rank, (cid, _) in enumerate(ranked):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]
