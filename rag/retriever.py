"""
DermaAgent - RAG Knowledge Retriever
Loads curated dermatology screening documents from rag/documents/, chunks them
by section, builds a TF-IDF vector index, and retrieves traceable passages for
the ExplanationAgent.
"""

from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "rag" / "documents"

CONDITION_FILE_HINTS = {
    "MEL": "melanoma.md",
    "MELANOMA": "melanoma.md",
    "NV": "melanocytic_nevi.md",
    "BCC": "basal_cell_carcinoma.md",
    "SCC": "squamous_cell_carcinoma.md",
    "AK": "actinic_keratosis.md",
    "AKIEC": "actinic_keratosis.md",
    "BKL": "benign_keratosis.md",
    "DF": "dermatofibroma.md",
    "VASC": "vascular_lesion.md",
}


class RAGRetriever:
    """Retrieves relevant, source-traced passages from the local knowledge base."""

    def __init__(self, docs_dir=None):
        self.docs_dir = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR
        self.chunks = []
        self.vectorizer = None
        self.doc_matrix = None
        self._build_index()

    def _parse_document_chunks(self, file_path):
        """Split a markdown/text knowledge document into traceable section chunks."""
        raw_text = file_path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()

        title = file_path.stem.replace("_", " ").title()
        reference = "DermaAgent Curated Knowledge Base"
        current_section = "Overview"
        buffer = []
        parsed_chunks = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("# ") and not stripped.startswith("## "):
                title = stripped[2:].strip()
                continue
            if stripped.lower().startswith("source:"):
                reference = stripped.split(":", 1)[1].strip()
                continue
            if stripped.startswith("## "):
                if buffer:
                    text = " ".join(buffer).strip()
                    if text:
                        parsed_chunks.append({
                            "source_file": file_path.name,
                            "title": title,
                            "section": current_section,
                            "reference": reference,
                            "text": text,
                        })
                    buffer = []
                current_section = stripped[3:].strip()
                continue
            if stripped:
                clean_line = re.sub(r"^[-*]\s+", "", stripped)
                buffer.append(clean_line)

        if buffer:
            text = " ".join(buffer).strip()
            if text:
                parsed_chunks.append({
                    "source_file": file_path.name,
                    "title": title,
                    "section": current_section,
                    "reference": reference,
                    "text": text,
                })

        return parsed_chunks

    def _build_index(self):
        """Load all documents from docs_dir and fit a TF-IDF vector index."""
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

        corpus = [
            f"{c['title']} {c['section']} {c['text']}" for c in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def document_count(self):
        """Return total number of source files indexed."""
        return len({c["source_file"] for c in self.chunks})

    def retrieve(self, query, top_k=3, condition_hint=None):
        """
        Retrieve top_k relevant passages for the screening query.
        Applies a small relevance boost when condition_hint matches a document.
        """
        if not self.chunks or self.vectorizer is None or self.doc_matrix is None:
            return []

        query_text = (query or "").strip()
        if not query_text and condition_hint:
            query_text = str(condition_hint)
        if not query_text:
            query_text = "skin lesion screening guidelines"

        q_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self.doc_matrix).flatten()

        hint_file = None
        if condition_hint:
            hint_file = CONDITION_FILE_HINTS.get(str(condition_hint).strip().upper())

        scored = []
        for idx, sim in enumerate(sims):
            chunk = self.chunks[idx]
            score = float(sim)
            if hint_file and chunk["source_file"] == hint_file:
                score += 0.25
            elif chunk["source_file"] == "general_screening_guide.md" and "uncertainty" in query_text.lower():
                score += 0.10
            scored.append((score, idx))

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
                "relevance_score": round(min(1.0, score), 4),
                "text": chunk["text"],
            })
            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":
    retriever = RAGRetriever()
    print(f"Indexed {retriever.document_count()} documents ({len(retriever.chunks)} chunks)")
    hits = retriever.retrieve(
        "melanoma bleeding irregular border change in size",
        top_k=3,
        condition_hint="MEL",
    )
    for item in hits:
        print(f"- [{item['source_file']} :: {item['section']}] (score={item['relevance_score']})")
        print(f"  {item['text'][:120]}...")
