"""
frame_processor.py
------------------
Orchestrates full pipeline:
  CV (multi-zone) → Groq (full analysis) → unified rich result dict
"""

import asyncio
import logging
import time
from typing import Optional, Dict, Any, List

from cache_service import CacheService, CachedResult
from cv_model_service import CVModelService, ZoneIssue
from groq_service import GroqService

logger = logging.getLogger(__name__)


def _zone_to_dict(z: ZoneIssue) -> Dict:
    return {
        "zone": z.zone, "issue": z.issue, "severity": z.severity,
        "confidence": z.confidence, "bbox_rel": list(z.bbox_rel),
        "explanation": z.explanation,
    }


class FrameProcessor:
    def __init__(self, groq_api_key: Optional[str] = None):
        self.cv    = CVModelService()
        self.cache = CacheService(ttl_seconds=1.5, similarity_threshold=0.95)
        self.groq  = GroqService(api_key=groq_api_key)
        self._min_interval   = 1.0 / 3.0
        self._last_processed = 0.0
        self._last_rich: Optional[Dict[str, Any]] = None

    async def process(self, jpeg_bytes: bytes) -> Dict[str, Any]:
        now = time.monotonic()

        if now - self._last_processed < self._min_interval:
            cached = self.cache.get_cached_result()
            if cached and self._last_rich:
                return {**self._last_rich, "source": "cache"}

        self._last_processed = now

        try:
            frame = CVModelService._decode(jpeg_bytes)
        except Exception:
            frame = None

        if frame is not None and self.cache.is_similar_frame(frame):
            cached = self.cache.get_cached_result()
            if cached and self._last_rich:
                return {**self._last_rich, "source": "similar_frame"}

        # ── CV pipeline ───────────────────────────────────────────────
        cv_result = await asyncio.to_thread(self.cv.process_frame, jpeg_bytes)
        if cv_result is None:
            return {"error": "Frame decode failed", "timestamp": time.time()}

        if frame is not None:
            self.cache.update_last_frame(frame)

        zones_dicts = [_zone_to_dict(z) for z in cv_result.zones]

        # ── Groq decision ─────────────────────────────────────────────
        prev_condition    = self.cache.get_last_condition()
        condition_changed = prev_condition != cv_result.condition
        call_groq         = self.cache.should_call_groq(condition_changed)

        if call_groq:
            try:
                self.cache.mark_groq_called()
                rich = await self.groq.get_analysis(
                    condition      = cv_result.condition,
                    severity       = cv_result.severity,
                    confidence     = cv_result.confidence,
                    zones          = zones_dicts,
                    face_shape     = cv_result.face_shape,
                    cv_explanation = cv_result.explanation,
                )
            except Exception as exc:
                logger.warning("Groq error: %s", exc)
                rich = self.groq._fallback(cv_result.condition, cv_result.severity, cv_result.face_shape)
        else:
            if self._last_rich:
                rich = self._last_rich
            else:
                rich = self.groq._fallback(cv_result.condition, cv_result.severity, cv_result.face_shape)

        # ── Cache ─────────────────────────────────────────────────────
        self.cache.set_result(CachedResult(
            condition  = cv_result.condition,
            severity   = cv_result.severity,
            confidence = cv_result.confidence,
            advice     = rich.get("problems", [""])[0] if rich.get("problems") else "",
        ))

        payload = {
            # ── Core ──────────────────────────────────────────────────
            "condition":        cv_result.condition,
            "severity":         cv_result.severity,
            "confidence":       round(cv_result.confidence, 3),
            "face_detected":    cv_result.face_detected,
            "face_shape":       cv_result.face_shape,
            "face_bbox_rel":    list(cv_result.face_bbox_rel) if cv_result.face_bbox_rel else None,
            "source":           "live",
            "groq_used":        call_groq,
            "timestamp":        time.time(),
            # ── Zones (for frontend overlay boxes) ───────────────────
            "zones":            zones_dicts,
            "heatmap":          cv_result.heatmap,
            "cv_explanation":   cv_result.explanation,
            "metrics":          cv_result.metrics,
            # ── Groq rich output ──────────────────────────────────────
            "severity_score":   rich.get("severity_score", 3),
            "diseases_detected":rich.get("diseases_detected", []),
            "explanation":      rich.get("explanation", cv_result.explanation),
            "problems":         rich.get("problems", []),
            "remedies":         rich.get("remedies", []),
            "medicines":        rich.get("medicines", []),
            "products":         rich.get("products", []),
            "grooming":         rich.get("grooming", {}),
            "urgency":          rich.get("urgency", "low"),
            "see_doctor":       rich.get("see_doctor", False),
        }

        self._last_rich = payload
        return payload

    async def close(self):
        await self.groq.close()
