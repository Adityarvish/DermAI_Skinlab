"""
groq_service.py
---------------
Calls Groq LLM (llama3-70b-8192) with full context:
  - Multi-zone detections
  - Face shape
  - CV explanation
Returns complete analysis: diseases, explainability, beauty advice,
ingredient-aware products, and personalized grooming.
"""

import os
import json
import logging
from typing import Optional, Dict, Any, List

import httpx

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama3-70b-8192"

SYSTEM_PROMPT = """You are an expert AI dermatologist, cosmetic scientist, and grooming consultant.
Given multi-zone skin analysis data, respond ONLY with valid JSON (no markdown fences, no extra text).

Required schema:
{
  "condition": "<primary condition name>",
  "severity_score": <1-10 integer>,
  "diseases_detected": [
    {"name": "<condition>", "zone": "<face zone>", "severity": "<mild|moderate|severe>", "confidence_pct": <int>}
  ],
  "explanation": "<2 sentence WHY the AI detected this — mention specific visual cues like redness, texture, brightness>",
  "problems": ["<specific skin problem>", ...],
  "remedies": ["<home remedy with ingredient>", ...],
  "medicines": [
    {"name": "<medicine name>", "type": "<cream|serum|tablet|wash|patch>", "active_ingredient": "<key ingredient>", "ingredient_benefit": "<why this ingredient helps>", "note": "<usage note>"}
  ],
  "products": [
    {"name": "<product name>", "category": "<cleanser|moisturiser|sunscreen|serum|toner|eye_cream>", "key_ingredient": "<ingredient>", "ingredient_benefit": "<why this ingredient helps for this skin type>", "why": "<personalized reason>"}
  ],
  "grooming": {
    "face_shape": "<shape>",
    "hairstyle": "<specific hairstyle recommendation based on face shape>",
    "beard_tip": "<beard or facial hair advice for this face shape>",
    "skin_habits": ["<daily skin habit tip>", "<weekly tip>"]
  },
  "urgency": "<low|medium|high>",
  "see_doctor": <true|false>
}

Rules:
- diseases_detected: list ALL zones with issues, not just dominant
- explanation: be specific about WHY (e.g. "red channel dominance + high texture variance → inflammation")  
- medicines active_ingredient: real ingredients (salicylic acid, benzoyl peroxide, retinol, niacinamide, etc.)
- products key_ingredient: match to the detected issue
- grooming.hairstyle: specific based on detected face_shape (oval→any style, round→height on top, square→soft layers, heart→chin-length, oblong→volume on sides)
- Keep each string under 15 words. Return 3 items per array where possible."""


class GroqService:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self._client = httpx.AsyncClient(timeout=12.0)

    async def get_analysis(
        self,
        condition: str,
        severity: str,
        confidence: float,
        zones: List[Dict] = None,
        face_shape: str = "unknown",
        cv_explanation: str = "",
    ) -> Dict[str, Any]:
        if not self.api_key:
            return self._fallback(condition, severity, face_shape)

        zones_desc = ""
        if zones:
            active = [z for z in zones if z.get("issue") != "clear"]
            if active:
                zones_desc = "Zone detections: " + "; ".join(
                    f"{z['zone']}={z['issue']}({z['severity']}, conf={z['confidence']:.0%})"
                    for z in active
                )

        user_msg = (
            f"Primary condition: {condition} | Severity: {severity} | Confidence: {confidence:.0%}\n"
            f"Face shape: {face_shape}\n"
            f"{zones_desc}\n"
            f"CV analysis: {cv_explanation}\n"
            "Generate complete dermatology + grooming analysis."
        )

        payload = {
            "model": GROQ_MODEL,
            "max_tokens": 900,
            "temperature": 0.25,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
        }

        try:
            resp = await self._client.post(
                GROQ_API_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()

            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"): raw = raw[4:]
                raw = raw.split("```")[0]

            data = json.loads(raw.strip())
            return self._normalise(data, condition, severity, face_shape)

        except Exception as exc:
            logger.warning("Groq call failed: %s", exc)
            return self._fallback(condition, severity, face_shape)

    @staticmethod
    def _normalise(data: Dict, condition: str, severity: str, face_shape: str) -> Dict[str, Any]:
        grooming = data.get("grooming", {})
        if isinstance(grooming, list):  # model returned list instead of dict
            grooming = {"skin_habits": grooming}
        return {
            "condition":         data.get("condition", condition),
            "severity_score":    int(data.get("severity_score", 3)),
            "diseases_detected": data.get("diseases_detected", []),
            "explanation":       data.get("explanation", ""),
            "problems":          data.get("problems", []),
            "remedies":          data.get("remedies", []),
            "medicines":         data.get("medicines", []),
            "products":          data.get("products", []),
            "grooming": {
                "face_shape":  grooming.get("face_shape", face_shape),
                "hairstyle":   grooming.get("hairstyle", ""),
                "beard_tip":   grooming.get("beard_tip", ""),
                "skin_habits": grooming.get("skin_habits", []),
            },
            "urgency":     data.get("urgency", "low"),
            "see_doctor":  bool(data.get("see_doctor", False)),
        }

    @staticmethod
    def _fallback(condition: str, severity: str, face_shape: str = "oval") -> Dict[str, Any]:
        HAIRSTYLES = {
            "oval":   "Most styles suit oval face — try textured quiff or side-part",
            "round":  "Add height on top — pompadour or faux-hawk to elongate",
            "square": "Soft layers or side-swept cut to soften jaw line",
            "heart":  "Chin-length styles or side parting to balance wide forehead",
            "oblong": "Volume on sides — waves or curls to add width",
            "unknown":"Side-part or undercut works for most face shapes",
        }
        BEARDS = {
            "oval":   "Any beard style; full beard or stubble both complement well",
            "round":  "Keep sides short, grow chin beard to add length",
            "square": "Full rounded beard softens angular jawline",
            "heart":  "Full chin beard balances narrow chin vs wide forehead",
            "oblong": "Full sides beard adds width; avoid very long chin beard",
            "unknown":"Medium stubble is universally flattering",
        }
        library = {
            "acne": {
                "diseases_detected": [{"name":"Acne Vulgaris","zone":"cheeks/forehead","severity":severity,"confidence_pct":77}],
                "explanation": "Red channel dominance and high Laplacian variance (texture) indicate inflamed follicles. Clustered elevated regions in cheek zones suggest active papules or pustules.",
                "problems": ["Clogged pores causing pimples", "Excess sebum production", "Bacterial inflammation (C. acnes)"],
                "remedies": ["Diluted tea tree oil (5%) spot treatment", "Honey + cinnamon mask 20 min weekly", "Ice compress to reduce active swelling"],
                "medicines": [
                    {"name":"Benzoyl Peroxide 2.5%","type":"cream","active_ingredient":"Benzoyl Peroxide","ingredient_benefit":"Kills acne bacteria and reduces sebum","note":"Thin layer at night, start 3×/week"},
                    {"name":"Salicylic Acid Cleanser","type":"wash","active_ingredient":"Salicylic Acid 2%","ingredient_benefit":"BHA that penetrates pores to dissolve oil plugs","note":"Twice daily, avoid eye area"},
                    {"name":"Clindamycin Gel","type":"cream","active_ingredient":"Clindamycin 1%","ingredient_benefit":"Antibiotic reduces C. acnes bacteria","note":"Prescription needed; apply once daily"},
                ],
                "products": [
                    {"name":"CeraVe Foaming Cleanser","category":"cleanser","key_ingredient":"Niacinamide","ingredient_benefit":"Reduces inflammation and regulates sebum","why":"Non-comedogenic; ideal for acne-prone skin"},
                    {"name":"Paula's Choice 2% BHA","category":"serum","key_ingredient":"Salicylic Acid","ingredient_benefit":"Exfoliates inside pores preventing clogging","why":"Targets blackheads and active breakouts"},
                    {"name":"EltaMD UV Clear SPF46","category":"sunscreen","key_ingredient":"Niacinamide + Zinc","ingredient_benefit":"Calms redness while protecting post-acne marks","why":"Lightweight; won't clog pores"},
                ],
                "severity_score": 6, "urgency": "medium", "see_doctor": False,
            },
            "dark_circles": {
                "diseases_detected": [{"name":"Periorbital Hyperpigmentation","zone":"under-eye","severity":severity,"confidence_pct":72}],
                "explanation": "Low brightness value and blue-channel dominance in under-eye zone indicate thin skin revealing underlying vasculature. Periorbital shadowing detected via darkness gradient.",
                "problems": ["Thin under-eye skin revealing blood vessels", "Melanin accumulation under eye", "Possible fluid retention"],
                "remedies": ["Cold cucumber slices 10 min daily", "Rose water + almond oil gentle massage", "Sleep 7-9 hrs on elevated pillow"],
                "medicines": [
                    {"name":"Vitamin K Eye Cream","type":"cream","active_ingredient":"Vitamin K","ingredient_benefit":"Strengthens capillaries reducing dark appearance","note":"Gently pat around orbital bone"},
                    {"name":"Kojic Acid 1% Serum","type":"serum","active_ingredient":"Kojic Acid","ingredient_benefit":"Inhibits melanin production","note":"Avoid direct eye contact; use SPF after"},
                ],
                "products": [
                    {"name":"The Ordinary Caffeine Solution","category":"eye_cream","key_ingredient":"Caffeine 5%","ingredient_benefit":"Constricts blood vessels reducing dark bluish tint","why":"Directly targets vascular dark circles"},
                    {"name":"Olay Eyes Ultimate Eye Cream","category":"eye_cream","key_ingredient":"Niacinamide + Peptides","ingredient_benefit":"Brightens + firms thin under-eye skin","why":"Multi-action for dark circles + puffiness"},
                ],
                "severity_score": 4, "urgency": "low", "see_doctor": False,
            },
            "oily": {
                "diseases_detected": [{"name":"Seborrhea","zone":"t-zone","severity":severity,"confidence_pct":74}],
                "explanation": "High brightness and saturation in forehead and nose zones indicate excess sebum reflecting light. Glossy texture pattern consistent with overactive sebaceous glands.",
                "problems": ["Overactive sebaceous glands", "Enlarged visible pores", "Prone to blackheads and breakouts"],
                "remedies": ["Kaolin clay mask twice weekly", "Blotting papers to manage midday shine", "Green tea toner (cooled) as astringent"],
                "medicines": [
                    {"name":"Niacinamide 10% Serum","type":"serum","active_ingredient":"Niacinamide","ingredient_benefit":"Regulates sebum production in pores","note":"Morning and evening after cleanser"},
                    {"name":"Adapalene 0.1% Gel","type":"cream","active_ingredient":"Adapalene (retinoid)","ingredient_benefit":"Normalises cell turnover reducing oil production","note":"OTC available; use only at night"},
                ],
                "products": [
                    {"name":"Neutrogena Oil-Free Moisturiser","category":"moisturiser","key_ingredient":"Hyaluronic Acid","ingredient_benefit":"Hydrates without adding oil to skin","why":"Stops overproduction caused by dehydration"},
                    {"name":"The Ordinary Niacinamide 10%","category":"serum","key_ingredient":"Niacinamide + Zinc","ingredient_benefit":"Zinc reduces sebum; niacinamide minimises pores","why":"Evidence-based oil control combo"},
                ],
                "severity_score": 3, "urgency": "low", "see_doctor": False,
            },
            "normal skin": {
                "diseases_detected": [],
                "explanation": "All facial zones show balanced saturation, brightness, and texture values. No significant redness, dark spots, or elevated Laplacian variance detected.",
                "problems": ["Maintain healthy barrier function", "Prevent UV-induced damage", "Light seasonal hydration adjustment"],
                "remedies": ["Green tea face rinse for antioxidants", "Weekly gentle exfoliation with oat scrub", "2L water daily for skin hydration"],
                "medicines": [
                    {"name":"Vitamin C 10% Serum","type":"serum","active_ingredient":"L-Ascorbic Acid","ingredient_benefit":"Antioxidant that brightens and prevents sun damage","note":"Apply every morning before SPF"},
                ],
                "products": [
                    {"name":"CeraVe AM Moisturiser SPF30","category":"sunscreen","key_ingredient":"Ceramides + SPF30","ingredient_benefit":"Ceramides restore barrier; SPF prevents photoaging","why":"All-in-one for normal maintenance skin"},
                    {"name":"La Roche-Posay Toleriane Cleanser","category":"cleanser","key_ingredient":"Glycerin + Ceramides","ingredient_benefit":"Maintains moisture balance during cleansing","why":"Gentle enough for daily use without stripping"},
                ],
                "severity_score": 1, "urgency": "low", "see_doctor": False,
            },
        }
        cond_key = condition.lower()
        data = library.get(cond_key)
        if not data:
            # Find best partial match
            for key in library:
                if key in cond_key or cond_key in key:
                    data = library[key]; break
            else:
                data = library["normal skin"]

        sev_map = {"severe": 8, "moderate": 5, "mild": 3, "none": 1}
        result = dict(data)
        result["condition"] = condition
        result["severity_score"] = sev_map.get(severity, 3)
        result["grooming"] = {
            "face_shape":  face_shape,
            "hairstyle":   HAIRSTYLES.get(face_shape, HAIRSTYLES["unknown"]),
            "beard_tip":   BEARDS.get(face_shape, BEARDS["unknown"]),
            "skin_habits": ["Cleanse → tone → moisturise → SPF every morning", "Double cleanse at night; never sleep with makeup"],
        }
        return result

    async def close(self):
        await self._client.aclose()
