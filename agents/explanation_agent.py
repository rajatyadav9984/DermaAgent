"""
DermaAgent - Explanation Agent
Combines image prediction, confidence/uncertainty, multimodal symptom context,
screening priority, FAISS RAG-retrieved medical knowledge passages, and Grad-CAM
visual explainability into a clear, grounded explanation. Optionally uses an
environment-configured LLM API when LLM_PROVIDER and LLM_API_KEY are set.
"""

import os
from pathlib import Path
import requests

CONDITION_LABELS = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevi (Mole)",
    "BCC": "Basal Cell Carcinoma",
    "AKIEC": "Actinic Keratosis / Bowen's Disease",
    "BKL": "Benign Keratosis",
    "DF": "Dermatofibroma",
    "VASC": "Vascular Lesion",
}

STANDARD_DISCLAIMER = (
    "Derma Agent is an educational and preliminary skin screening prototype. "
    "It does not provide medical diagnoses and is not a substitute for professional medical advice."
)


class ExplanationAgent:
    """Builds plain-language explanations backed by RAG passages and Grad-CAM."""

    def __init__(self):
        self.name = "ExplanationAgent"

    def _synthesize_with_llm(self, prompt_text):
        """
        Optionally call an external LLM using environment variables (never hardcoded).
        Returns synthesized string or None if disabled/unavailable.
        """
        provider = os.environ.get("LLM_PROVIDER", "none").strip().lower()
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        if not api_key or provider in {"", "none", "local"}:
            return None

        try:
            if provider == "openai":
                model = os.environ.get("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "temperature": 0.2,
                        "max_tokens": 220,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a cautious medical screening assistant. Summarize only the provided "
                                    "screening findings and retrieved reference passages in plain language. "
                                    "Cite the source filenames provided, never invent claims, and remind the user "
                                    "that this is not a medical diagnosis."
                                ),
                            },
                            {"role": "user", "content": prompt_text},
                        ],
                    },
                    timeout=8,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"].strip()
                    if content:
                        return content

            elif provider == "gemini":
                model = os.environ.get("LLM_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
                resp = requests.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt_text}]}],
                        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 240},
                    },
                    timeout=8,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        if parts and parts[0].get("text"):
                            return parts[0]["text"].strip()
        except Exception:
            return None

        return None

    def process(
        self,
        prediction_result=None,
        uncertainty_result=None,
        risk_result=None,
        symptom_features=None,
        rag_passages=None,
        gradcam_path=None,
    ):
        """Synthesize a readable screening explanation grounded in RAG passages."""
        prediction_result = prediction_result or {}
        uncertainty_result = uncertainty_result or {}
        risk_result = risk_result or {}
        symptom_features = symptom_features or {}
        rag_passages = list(rag_passages or [])

        raw_code = str(prediction_result.get("disease", "")).strip()
        label = CONDITION_LABELS.get(raw_code.upper(), raw_code or "Unknown")
        confidence = float(prediction_result.get("confidence", 0.0))
        alignment = prediction_result.get("multimodal_alignment", "Aligned")
        mismatch_note = prediction_result.get("mismatch_note")

        unc_level = uncertainty_result.get("uncertainty_level", "Moderate")
        top2_margin = uncertainty_result.get("top2_margin", 0.0)
        priority = risk_result.get("priority_level", "Moderate")

        symptoms = symptom_features.get("normalized_symptoms", [])
        duration = symptom_features.get("duration", "")
        body_area = symptom_features.get("body_area", "")

        context_bits = []
        if symptoms:
            context_bits.append("symptoms: " + ", ".join(s.replace("_", " ") for s in symptoms))
        if duration:
            context_bits.append(f"duration: {duration}")
        if body_area:
            context_bits.append(f"body area: {body_area}")
        context_text = "; ".join(context_bits) if context_bits else "image evidence only (no symptoms entered)"

        base_summary = (
            f"The screening model identified {label} ({raw_code}) as the leading candidate "
            f"with {confidence:.1f}% confidence and {unc_level.lower()} uncertainty "
            f"(top-2 margin: {top2_margin:.1f}%). Based on {context_text}, the assigned "
            f"screening priority is {priority}."
        )
        if mismatch_note:
            base_summary += f" Note: {mismatch_note}"

        if rag_passages:
            top_rag = rag_passages[0]
            snippet = top_rag["text"][:220].rstrip()
            if len(top_rag["text"]) > 220:
                snippet += "..."
            base_summary += (
                f" Reference context ({top_rag['title']} - {top_rag['section']}, "
                f"source: {top_rag['source_file']}): {snippet}"
            )

        rag_context_block = "\n".join(
            f"- [{p['source_file']} :: {p['section']}]: {p['text']}" for p in rag_passages
        )
        llm_prompt = (
            f"Screening Findings:\n{base_summary}\n\n"
            f"Retrieved Reference Passages:\n{rag_context_block}\n\n"
            "Write a concise 3-4 sentence patient-friendly explanation strictly grounded in these passages, "
            "citing the source filenames."
        )
        llm_text = self._synthesize_with_llm(llm_prompt)
        generation_mode = "llm_grounded" if llm_text else "extractive_grounded"
        final_summary = llm_text or base_summary

        key_points = [
            f"Leading candidate: {label} ({confidence:.1f}% confidence).",
            f"Multimodal evidence status: {alignment}.",
            f"Screening priority: {priority} ({risk_result.get('urgency_timeline', 'Routine Check')}).",
        ]
        if rag_passages:
            top_passage = rag_passages[0]
            key_points.append(
                f"Reference knowledge ({top_passage['title']} - {top_passage['section']}): "
                f"{top_passage['text'][:180].rstrip()}..."
            )

        gradcam_exists = False
        gradcam_str = None
        if gradcam_path:
            p = Path(gradcam_path)
            gradcam_exists = p.exists()
            gradcam_str = str(p)

        return {
            "agent": self.name,
            "summary": final_summary,
            "key_points": key_points,
            "rag_passages": rag_passages,
            "rag_sources": [f"{p['source_file']} ({p['section']})" for p in rag_passages],
            "generation_mode": generation_mode,
            "gradcam_available": gradcam_exists,
            "gradcam_path": gradcam_str,
            "limitations": STANDARD_DISCLAIMER,
        }

    def answer_question(self, question, disease=None, rag_passages=None, symptom_features=None):
        """Answer a user question about a predicted condition using retrieved RAG passages."""
        question_clean = str(question or "").strip()
        rag_passages = list(rag_passages or [])
        symptom_features = symptom_features or {}
        raw_code = str(disease or "").strip()
        label = CONDITION_LABELS.get(raw_code.upper(), raw_code or "the screened skin condition")

        rag_context_block = "\n".join(
            f"- [{p['source_file']} :: {p['section']}]: {p['text']}" for p in rag_passages
        )
        llm_prompt = (
            f"User Question: {question_clean}\n"
            f"Predicted Condition Context: {label}\n"
            f"User Symptoms Context: {', '.join(symptom_features.get('normalized_symptoms', [])) or 'None provided'}\n\n"
            f"Retrieved Reference Passages:\n{rag_context_block}\n\n"
            "Answer the user's question in 2-4 concise, plain-language sentences using only the retrieved "
            "passages. Cite the source filenames and clearly note this is preliminary screening information."
        )
        llm_text = self._synthesize_with_llm(llm_prompt)
        generation_mode = "llm_grounded" if llm_text else "extractive_grounded"

        if llm_text:
            final_answer = llm_text
        elif rag_passages:
            snippets = []
            for passage in rag_passages[:2]:
                snippet = passage["text"][:240].rstrip()
                if len(passage["text"]) > 240:
                    snippet += "..."
                snippets.append(f"[{passage['source_file']} - {passage['section']}]: {snippet}")
            final_answer = (
                f"Based on retrieved dermatology references for {label}: " + " ".join(snippets)
            )
        else:
            final_answer = (
                f"No specific passage matched your question for {label}. "
                "Please consult a qualified healthcare professional or dermatologist for personal medical guidance."
            )

        return {
            "agent": self.name,
            "question": question_clean,
            "disease": label,
            "answer": final_answer,
            "rag_passages": rag_passages,
            "rag_sources": [f"{p['source_file']} ({p['section']})" for p in rag_passages],
            "generation_mode": generation_mode,
            "limitations": STANDARD_DISCLAIMER,
        }


if __name__ == "__main__":
    agent = ExplanationAgent()
    res = agent.process(
        prediction_result={"disease": "MEL", "confidence": 81.5, "multimodal_alignment": "Aligned"},
        uncertainty_result={"uncertainty_level": "Low", "top2_margin": 64.2},
        risk_result={"priority_level": "High", "urgency_timeline": "Within 1-2 Weeks"},
        symptom_features={"normalized_symptoms": ["bleeding"], "duration": "2 months", "body_area": "Back"},
    )
    print(res["generation_mode"], "->", res["summary"])
