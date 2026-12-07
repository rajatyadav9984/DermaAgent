"""
DermaAgent - Symptom Analysis Agent
Normalizes user-reported symptoms and optional free-text descriptions into
structured clinical context features, evaluates sun-exposure/body-area context,
and computes symptom compatibility scores for multimodal fusion.
"""

import re

SYMPTOM_SYNONYMS = {
    "itching": ["itch", "itchy", "itching", "irritation", "irritated", "pruritus", "scratch", "scratching"],
    "redness": ["red", "redness", "erythema", "inflamed", "inflammation", "pink", "flushed"],
    "pain": ["pain", "painful", "ache", "aching", "sore", "tender", "tenderness", "hurts"],
    "swelling": ["swell", "swelling", "swollen", "bump", "lump", "raised", "puffy"],
    "bleeding": ["bleed", "bleeding", "blood", "ooze", "oozing", "weeping"],
    "scaling": ["scale", "scaly", "scaling", "flaky", "flaking", "peeling", "dry", "rough"],
    "burning": ["burn", "burning", "sting", "stinging", "tingling"],
    "crusting": ["crust", "crusted", "crusting", "scab", "scabbing", "ulcer"],
    "change_in_size": ["growing", "grow", "enlarging", "bigger", "spread", "spreading", "change in size", "size"],
    "change_in_color": ["darker", "darkening", "color change", "multicolor", "change in color", "pigment"],
}

ALARM_SYMPTOMS = {"bleeding", "change_in_size", "change_in_color", "crusting"}

SUN_EXPOSED_AREAS = {"face", "scalp", "neck", "chest", "back", "arm", "hand", "ear"}

# Lightweight clinical compatibility weights between symptoms and lesion categories
CONDITION_SYMPTOM_PROFILES = {
    "MEL": {"change_in_size": 0.9, "change_in_color": 0.9, "bleeding": 0.7, "itching": 0.5, "crusting": 0.5},
    "NV": {"itching": 0.2, "redness": 0.1},
    "BCC": {"bleeding": 0.85, "crusting": 0.8, "scaling": 0.5, "pain": 0.4, "change_in_size": 0.6},
    "SCC": {"bleeding": 0.85, "crusting": 0.85, "scaling": 0.75, "pain": 0.7, "change_in_size": 0.75},
    "AK": {"scaling": 0.9, "burning": 0.65, "itching": 0.6, "redness": 0.65, "crusting": 0.5},
    "AKIEC": {"scaling": 0.9, "burning": 0.65, "itching": 0.6, "redness": 0.65, "crusting": 0.5},
    "BKL": {"scaling": 0.6, "itching": 0.4, "swelling": 0.2},
    "DF": {"swelling": 0.5, "itching": 0.4, "pain": 0.35},
    "VASC": {"bleeding": 0.55, "redness": 0.7, "swelling": 0.4},
}


class SymptomAgent:
    """Extracts and normalizes multimodal symptom and patient-context features."""

    def __init__(self):
        self.name = "SymptomAgent"

    def _normalize_symptom_token(self, raw_token):
        token = str(raw_token or "").strip().lower()
        if not token:
            return None
        if token in SYMPTOM_SYNONYMS:
            return token
        for canonical, aliases in SYMPTOM_SYNONYMS.items():
            for alias in aliases:
                if alias == token or re.search(r"\b" + re.escape(alias) + r"\b", token):
                    return canonical
        return token.replace(" ", "_")

    def _extract_from_description(self, description):
        text = str(description or "").strip().lower()
        found = []
        if not text:
            return found
        for canonical, aliases in SYMPTOM_SYNONYMS.items():
            for alias in aliases:
                if re.search(r"\b" + re.escape(alias) + r"\b", text):
                    if canonical not in found:
                        found.append(canonical)
                    break
        return found

    def _compute_compatibility(self, normalized_symptoms, duration, body_area):
        scores = {}
        symptom_set = set(normalized_symptoms)
        area_lower = str(body_area or "").strip().lower()
        duration_lower = str(duration or "").strip().lower()

        is_sun_exposed = any(a in area_lower for a in SUN_EXPOSED_AREAS)
        is_recent_change = any(k in duration_lower for k in ["week", "month", "recent", "new"])

        for cond, profile in CONDITION_SYMPTOM_PROFILES.items():
            if not symptom_set:
                base = 0.5
            else:
                matched = sum(profile.get(s, 0.15) for s in symptom_set)
                base = min(1.0, matched / max(1.0, len(symptom_set) * 0.85))

            if is_sun_exposed and cond in {"AK", "AKIEC", "BCC", "SCC"}:
                base = min(1.0, base + 0.12)
            if is_recent_change and cond in {"MEL", "SCC", "BCC"}:
                base = min(1.0, base + 0.10)
            if not symptom_set and cond in {"NV", "BKL", "DF"}:
                base = min(1.0, base + 0.15)

            scores[cond] = round(base, 4)

        return scores

    def process(self, symptoms=None, duration=None, body_area=None, description=None, followup_answers=None):
        """
        Normalize symptom list and optional text description into structured features.
        """
        raw_symptoms = list(symptoms or [])
        followup_answers = followup_answers or {}

        # Merge follow-up answers if provided
        if not duration and followup_answers.get("duration"):
            duration = followup_answers.get("duration")
        if not body_area and followup_answers.get("body_area"):
            body_area = followup_answers.get("body_area")
        if followup_answers.get("extra_symptoms"):
            extra = followup_answers["extra_symptoms"]
            if isinstance(extra, list):
                raw_symptoms.extend(extra)
            elif isinstance(extra, str):
                raw_symptoms.extend([s.strip() for s in extra.split(",") if s.strip()])
        if followup_answers.get("evolution") in {"yes", "changed", "growing"}:
            raw_symptoms.append("change_in_size")

        normalized = []
        for s in raw_symptoms:
            norm = self._normalize_symptom_token(s)
            if norm and norm not in normalized:
                normalized.append(norm)

        extracted_from_text = self._extract_from_description(description)
        for s in extracted_from_text:
            if s not in normalized:
                normalized.append(s)

        if followup_answers.get("notes"):
            extra_text = self._extract_from_description(followup_answers["notes"])
            for s in extra_text:
                if s not in normalized:
                    normalized.append(s)

        alarm_flags = [s for s in normalized if s in ALARM_SYMPTOMS]
        compatibility = self._compute_compatibility(normalized, duration, body_area)

        provided_fields = sum([
            1 if normalized else 0,
            1 if duration else 0,
            1 if body_area else 0,
            1 if description else 0,
        ])

        return {
            "agent": self.name,
            "normalized_symptoms": normalized,
            "extracted_from_text": extracted_from_text,
            "duration": str(duration or "").strip(),
            "body_area": str(body_area or "").strip(),
            "description": str(description or "").strip(),
            "alarm_flags": alarm_flags,
            "symptom_count": len(normalized),
            "compatibility_scores": compatibility,
            "context_completeness": round(provided_fields / 4.0, 2),
        }


if __name__ == "__main__":
    agent = SymptomAgent()
    res = agent.process(
        symptoms=["irritation"],
        duration="2 months",
        body_area="Face",
        description="It feels slightly rough and started bleeding when rubbed."
    )
    print(res)
