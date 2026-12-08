"""
DermaAgent - FAISS-Backed RAG Knowledge Retriever
Loads curated dermatology screening documents from rag/documents/, chunks them
into passages, generates L2-normalized dense vector embeddings (TF-IDF + SVD),
indexes them in a FAISS IndexFlatIP vector database, and retrieves traceable
passages for the ExplanationAgent.
"""

from pathlib import Path
import re
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "rag" / "documents"

CONDITION_FILE_HINTS = {
    "MEL": "melanoma.md",
    "MELANOMA": "melanoma.md",
    "NV": "melanocytic_nevi.md",
    "BCC": "basal_cell_carcinoma.md",
    "AK": "actinic_keratosis.md",
    "AKIEC": "actinic_keratosis.md",
    "BKL": "benign_keratosis.md",
    "DF": "dermatofibroma.md",
    "VASC": "vascular_lesion.md",
}


class RAGRetriever:
    """FAISS-indexed vector retriever over curated dermatology knowledge documents."""

    def __init__(self, docs_dir=None, embedding_dim=32, max_chunk_words=120):
        self.docs_dir = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR
        self.target_dim = embedding_dim
        self.max_chunk_words = max_chunk_words

        self.chunks = []
        self.vectorizer = None
        self.svd = None
        self.tfidf_matrix = None
        self.dense_embeddings = None
        self.faiss_index = None
        self.embedding_dim = 0
        self.vector_backend = "uninitialized"

        self._build_index()

    def _split_long_text(self, text):
        words = text.split()
        if len(words) <= self.max_chunk_words:
            return [text]
        step = max(20, self.max_chunk_words - 20)
        parts = []
        for start in range(0, len(words), step):
            segment = " ".join(words[start : start + self.max_chunk_words]).strip()
            if segment:
                parts.append(segment)
            if start + self.max_chunk_words >= len(words):
                break
        return parts

    def _parse_document_chunks(self, file_path):
        """Preprocess and split a markdown/text document into traceable chunks."""
        raw_text = file_path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()

        title = file_path.stem.replace("_", " ").title()
        reference = "DermaAgent Curated Knowledge Base"
        current_section = "Overview"
        buffer = []
        parsed_chunks = []

        def flush_buffer():
            if not buffer:
                return
            combined = re.sub(r"\s+", " ", " ".join(buffer)).strip()
            if not combined:
                return
            for part in self._split_long_text(combined):
                parsed_chunks.append({
                    "source_file": file_path.name,
                    "title": title,
                    "section": current_section,
                    "reference": reference,
                    "text": part,
                })

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("# ") and not stripped.startswith("## "):
                title = stripped[2:].strip()
                continue
            if stripped.lower().startswith("source:"):
                reference = stripped.split(":", 1)[1].strip()
                continue
            if stripped.startswith("## "):
                flush_buffer()
                buffer = []
                current_section = stripped[3:].strip()
                continue
            if stripped:
                clean_line = re.sub(r"^[-*]\s+", "", stripped)
                buffer.append(clean_line)

        flush_buffer()
        return parsed_chunks

    @staticmethod
    def _l2_normalize(vectors):
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return arr / norms

    def _build_index(self):
        """Chunk documents, generate dense embeddings, and populate FAISS IndexFlatIP."""
        self.chunks = []
        if not self.docs_dir.exists():
            return

        doc_files = sorted(
            list(self.docs_dir.glob("*.md")) + list(self.docs_dir.glob("*.txt"))
        )
        for doc_file in doc_files:
            self.chunks.extend(self._parse_document_chunks(doc_file))

        if not self.chunks:
            return

        corpus = [f"{c['title']} {c['section']} {c['text']}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        n_samples, n_features = self.tfidf_matrix.shape
        dim = min(self.target_dim, max(1, n_samples - 1), max(1, n_features - 1))

        if dim >= 2:
            self.svd = TruncatedSVD(n_components=dim, random_state=42)
            dense = self.svd.fit_transform(self.tfidf_matrix)
        else:
            self.svd = None
            dense = self.tfidf_matrix.toarray()

        self.dense_embeddings = self._l2_normalize(dense)
        self.embedding_dim = int(self.dense_embeddings.shape[1])

        if HAS_FAISS:
            index = faiss.IndexFlatIP(self.embedding_dim)
            index.add(self.dense_embeddings)
            self.faiss_index = index
            self.vector_backend = "faiss"
        else:
            self.faiss_index = None
            self.vector_backend = "numpy_fallback"

    def document_count(self):
        """Return total number of unique source files indexed."""
        return len({c["source_file"] for c in self.chunks})

    def retrieve(self, query, top_k=3, condition_hint=None):
        """
        Retrieve top_k relevant passages using FAISS dense vector similarity
        combined with lexical TF-IDF matching and optional condition hints.
        """
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        query_text = (query or "").strip()
        if not query_text and condition_hint:
            query_text = str(condition_hint)
        if not query_text:
            query_text = "skin lesion screening guidelines"

        q_tfidf = self.vectorizer.transform([query_text])
        lexical_sims = cosine_similarity(q_tfidf, self.tfidf_matrix).flatten()

        q_dense = self.svd.transform(q_tfidf) if self.svd is not None else q_tfidf.toarray()
        q_dense = self._l2_normalize(q_dense)

        dense_sims = np.zeros(len(self.chunks), dtype=np.float32)
        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q_dense, len(self.chunks))
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self.chunks):
                    dense_sims[idx] = float(score)
        else:
            dense_sims = (self.dense_embeddings @ q_dense.T).flatten()

        hint_file = None
        if condition_hint:
            hint_file = CONDITION_FILE_HINTS.get(str(condition_hint).strip().upper())

        scored = []
        for idx in range(len(self.chunks)):
            chunk = self.chunks[idx]
            hybrid_score = 0.65 * max(0.0, float(dense_sims[idx])) + 0.35 * max(0.0, float(lexical_sims[idx]))
            if hint_file and chunk["source_file"] == hint_file:
                hybrid_score += 0.25
            elif chunk["source_file"] == "general_screening_guide.md" and "uncertainty" in query_text.lower():
                hybrid_score += 0.10
            scored.append((hybrid_score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)

        results = []
        seen_keys = set()
        for score, idx in scored:
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            dedup_key = (chunk["source_file"], chunk["section"])
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            results.append({
                "source_file": chunk["source_file"],
                "title": chunk["title"],
                "section": chunk["section"],
                "reference": chunk["reference"],
                "relevance_score": round(min(1.0, float(score)), 4),
                "vector_backend": self.vector_backend,
                "text": chunk["text"],
            })
            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":
    retriever = RAGRetriever()
    print(
        f"Indexed {retriever.document_count()} documents ({len(retriever.chunks)} chunks) "
        f"| backend={retriever.vector_backend} | dim={retriever.embedding_dim}"
    )
    hits = retriever.retrieve(
        "melanoma bleeding irregular border change in size",
        top_k=3,
        condition_hint="MEL",
    )
    for item in hits:
        print(f"- [{item['source_file']} :: {item['section']}] (score={item['relevance_score']}, backend={item['vector_backend']})")
        print(f"  {item['text'][:120]}...")
