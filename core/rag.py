"""Document RAG over the synthetic policy/procedure PDFs (plus an optional uploaded claim document).

Pipeline (LangChain): PyPDFLoader -> RecursiveCharacterTextSplitter (filename + page metadata)
-> FAISS vector store -> similarity or MMR retrieval with a cosine relevance score per chunk.

Embeddings: a local TF-IDF embedding class that implements LangChain's Embeddings interface. It needs
no API key or download, is deterministic (same input -> same scores), and keeps the cloud app fast.
Swapping in a neural embedding model is a one-line change in build_embeddings().
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    HAVE_LANGCHAIN = True
except Exception:  # pragma: no cover - minimal local test environments only
    HAVE_LANGCHAIN = False
    Embeddings = object  # type: ignore

    @dataclass
    class Document:  # type: ignore
        page_content: str
        metadata: dict = field(default_factory=dict)

ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = ROOT / "data" / "policies"

# Small domain thesaurus so a lay question still reaches policy wording.
SYNONYMS = {
    "leak": "escape of water burst pipe accidental water damage",
    "pipe": "burst pipe escape of water",
    "seepage": "gradual seepage damp exclusion",
    "rain": "storm water flood rainwater down-pipe",
    "flood": "flood inundation natural catastrophe endorsement",
    "stolen": "theft FIR keys",
    "theft": "theft FIR keys forcible entry",
    "engine": "engine hydrostatic lock water ingression",
    "crash": "collision accidental own damage",
    "covered": "what is covered cover exclusions",
    "evidence": "evidence checklist documents photographs surveyor report",
    "review": "human review senior claims handler",
}


class TfidfEmbeddings(Embeddings):
    """Deterministic local embeddings (L2-normalised TF-IDF) behind LangChain's Embeddings interface."""

    def __init__(self, corpus: list[str]):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                          min_df=1)
        self.vectorizer.fit(corpus)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self.vectorizer.transform(texts).toarray().astype("float32").tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def expand_query(query: str) -> str:
    extra = [v for k, v in SYNONYMS.items() if re.search(rf"\b{k}", query, re.I)]
    return query + (" " + " ".join(extra) if extra else "")


def _pdf_pages(data: bytes | Path, source: str) -> list[Document]:
    reader = PdfReader(io.BytesIO(data) if isinstance(data, bytes) else str(data))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": source, "page": i}))
    return docs


def _split(pages: list[Document]) -> list[Document]:
    if HAVE_LANGCHAIN:
        splitter = RecursiveCharacterTextSplitter(chunk_size=650, chunk_overlap=120,
                                                  separators=["\n\n", "\nSection", "\nClause", "\nStep",
                                                              "\n", ". ", " "])
        chunks = splitter.split_documents(pages)
    else:
        chunks = []
        for d in pages:
            text = d.page_content
            for start in range(0, len(text), 530):
                chunks.append(Document(page_content=text[start:start + 650], metadata=dict(d.metadata)))
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


class PolicyIndex:
    """Vector index over the policy PDFs plus any uploaded claim evidence."""

    def __init__(self, policy_dir: Path = POLICY_DIR, extra_files: list[tuple[str, bytes]] | None = None):
        pages: list[Document] = []
        for pdf in sorted(policy_dir.glob("*.pdf")):
            pages += _pdf_pages(pdf, pdf.name)
        for name, data in extra_files or []:
            for d in _pdf_pages(data, f"uploaded:{name}"):
                pages.append(d)
        self.chunks = _split(pages)
        if not self.chunks:
            raise RuntimeError(f"No PDF text found in {policy_dir}")
        texts = [c.page_content for c in self.chunks]
        self.embeddings = TfidfEmbeddings(texts)
        self.store = FAISS.from_documents(self.chunks, self.embeddings) if HAVE_LANGCHAIN else None
        self._matrix = np.array(self.embeddings.embed_documents(texts), dtype="float32")

    @property
    def sources(self) -> list[str]:
        return sorted({c.metadata["source"] for c in self.chunks})

    def _cosine(self, query: str) -> np.ndarray:
        q = np.array(self.embeddings.embed_query(query), dtype="float32")
        return self._matrix @ q

    def search(self, query: str, k: int = 3, strategy: str = "similarity",
               source_filter: str | None = None) -> list[dict[str, Any]]:
        """Return the top-k chunks with a cosine relevance score in [0, 1].

        strategy: "similarity" (first attempt) or "mmr" (diverse results, used on adaptive retry).
        source_filter: restrict to one source file (e.g. the policy wording for the claim's policy type).
        """
        expanded = expand_query(query)
        scores = self._cosine(expanded)
        if self.store is not None:
            fetch_k = max(k * 4, 12)
            if strategy == "mmr":
                docs = self.store.max_marginal_relevance_search(expanded, k=fetch_k, fetch_k=fetch_k * 2)
            else:
                docs = [d for d, _ in self.store.similarity_search_with_score(expanded, k=fetch_k)]
            order = [d.metadata["chunk_id"] for d in docs]
        else:
            order = list(np.argsort(-scores))
        results = []
        for cid in order:
            meta = self.chunks[cid].metadata
            if source_filter and meta["source"] != source_filter and not meta["source"].startswith("uploaded:"):
                continue
            results.append({"chunk_id": int(cid), "source": meta["source"], "page": int(meta["page"]),
                            "text": self.chunks[cid].page_content, "score": round(float(scores[cid]), 3)})
            if len(results) >= k:
                break
        if strategy != "mmr":
            results.sort(key=lambda r: -r["score"])
        return results


def policy_file_for(policy_type: str | None) -> str | None:
    return {"property": "home_shield_property_policy.pdf",
            "motor": "motor_comprehensive_policy.pdf"}.get((policy_type or "").lower())
