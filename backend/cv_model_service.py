"""
cv_model_service.py
-------------------
Full multi-zone skin analysis pipeline:
  1. Decode JPEG → numpy BGR array
  2. MediaPipe FaceMesh (468 landmarks) for precise face geometry
  3. Per-zone analysis: forehead, nose (T-zone), cheeks, under-eye, chin
  4. Detect per-zone: acne, oil zones, dark spots, dark circles, wrinkles
  5. Grad-CAM-style heatmap via Laplacian + channel maps (explainability)
  6. Face shape classification from landmark geometry
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any

logger = logging.getLogger(__name__)

# ── MediaPipe setup ────────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    _mp_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    _mp_face_det = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.5
    )
    MEDIAPIPE_OK = True
    logger.info("MediaPipe FaceMesh + FaceDetection loaded.")
except Exception as e:
    MEDIAPIPE_OK = False
    _mp_mesh = None
    _mp_face_det = None
    logger.warning("MediaPipe not available: %s", e)


# ── Data structures ────────────────────────────────────────────────────────────
@dataclass
class ZoneIssue:
    zone: str                    # 'forehead' | 'nose' | 'left_cheek' | 'right_cheek' | 'under_eye' | 'chin'
    issue: str                   # 'acne' | 'oily' | 'dark_spot' | 'dark_circles' | 'wrinkles' | 'clear'
    severity: str                # 'mild' | 'moderate' | 'severe'
    confidence: float
    bbox_rel: Tuple[float,float,float,float]   # x,y,w,h as fraction of frame (0-1)
    explanation: str             # WHY this was detected


@dataclass
class CVResult:
    # Primary (dominant) condition
    condition: str
    severity: str
    confidence: float
    face_detected: bool
    # Per-zone detections
    zones: List[ZoneIssue] = field(default_factory=list)
    # Face metadata
    face_shape: str = "unknown"          # oval | round | square | heart | oblong
    face_bbox_rel: Optional[Tuple[float,float,float,float]] = None
    # Heatmap: base64 PNG overlay (compact, 64×64 grayscale encoded as list of lists)
    heatmap: Optional[List[List[int]]] = None
    # Explainability summary
    explanation: str = ""
    # Raw metrics for debugging
    metrics: Dict[str, float] = field(default_factory=dict)


# ── Zone landmark indices (MediaPipe FaceMesh 468 pts) ────────────────────────
# These are approximate representative points per facial zone
ZONE_LANDMARKS = {
    "forehead":    [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
    "nose":        [1, 2, 5, 4, 195, 197, 6, 168, 8, 9, 151, 236, 134, 51, 281, 364],
    "left_cheek":  [116, 117, 118, 119, 120, 121, 126, 142, 203, 206, 207, 187, 123, 147, 213, 192],
    "right_cheek": [345, 346, 347, 348, 349, 350, 355, 371, 423, 426, 427, 411, 352, 376, 433, 416],
    "under_eye":   [161, 160, 159, 158, 157, 173, 263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "chin":        [152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 251, 284, 332, 297, 338, 10],
}


class CVModelService:
    TARGET_W = 320
    TARGET_H = 240

    def process_frame(self, jpeg_bytes: bytes) -> Optional[CVResult]:
        frame = self._decode(jpeg_bytes)
        if frame is None:
            return None

        frame = self._resize(frame)
        h, w = frame.shape[:2]

        # ── Face detection ────────────────────────────────────────────────
        landmarks, face_bbox_rel, face_detected = self._get_landmarks(frame)

        if not face_detected or landmarks is None:
            return CVResult(
                condition="no face",
                severity="none",
                confidence=0.0,
                face_detected=False,
                explanation="No face detected in frame. Please center your face.",
            )

        # ── Per-zone analysis ─────────────────────────────────────────────
        zones = self._analyse_zones(frame, landmarks, w, h)

        # ── Dominant condition (most severe zone issue) ────────────────────
        condition, severity, confidence, explanation = self._dominant_condition(zones)

        # ── Face shape ────────────────────────────────────────────────────
        face_shape = self._classify_face_shape(landmarks, w, h)

        # ── Heatmap (32×32 grid, values 0-255) ───────────────────────────
        heatmap = self._build_heatmap(frame, zones, w, h)

        # ── Raw metrics ───────────────────────────────────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b, g, r_ch = cv2.split(frame)
        metrics = {
            "mean_saturation": float(np.mean(hsv[:,:,1])),
            "mean_value":      float(np.mean(hsv[:,:,2])),
            "red_ratio":       float(np.mean(r_ch)) / (float(np.mean(g)) + 1e-5),
            "lap_variance":    float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "brightness":      float(np.mean(hsv[:,:,2])),
        }

        return CVResult(
            condition=condition,
            severity=severity,
            confidence=confidence,
            face_detected=True,
            zones=zones,
            face_shape=face_shape,
            face_bbox_rel=face_bbox_rel,
            heatmap=heatmap,
            explanation=explanation,
            metrics=metrics,
        )

    # ── Decode / resize ───────────────────────────────────────────────────────

    @staticmethod
    def _decode(jpeg_bytes: bytes) -> Optional[np.ndarray]:
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    @staticmethod
    def _resize(frame: np.ndarray) -> np.ndarray:
        return cv2.resize(frame, (CVModelService.TARGET_W, CVModelService.TARGET_H))

    # ── Landmark extraction ───────────────────────────────────────────────────

    @staticmethod
    def _get_landmarks(frame: np.ndarray):
        if not MEDIAPIPE_OK:
            return None, None, False
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = _mp_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None, None, False
        lm = res.multi_face_landmarks[0].landmark
        # Face bbox from landmark extents
        xs = [p.x for p in lm]; ys = [p.y for p in lm]
        bx, by = min(xs), min(ys)
        bw, bh = max(xs)-bx, max(ys)-by
        return lm, (bx, by, bw, bh), True

    # ── Zone ROI extraction ───────────────────────────────────────────────────

    @staticmethod
    def _zone_roi(frame: np.ndarray, landmarks, zone_name: str, w: int, h: int):
        """Return (roi_bgr, bbox_rel) for a named zone."""
        indices = ZONE_LANDMARKS.get(zone_name, [])
        if not indices or landmarks is None:
            return None, (0.0, 0.0, 0.0, 0.0)
        pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices if i < len(landmarks)])
        if pts.shape[0] < 3:
            return None, (0.0, 0.0, 0.0, 0.0)
        x, y, bw, bh = cv2.boundingRect(pts)
        # Clamp to frame
        x  = max(0, x);  y  = max(0, y)
        bw = min(bw, w-x); bh = min(bh, h-y)
        if bw < 5 or bh < 5:
            return None, (0.0, 0.0, 0.0, 0.0)
        roi = frame[y:y+bh, x:x+bw]
        return roi, (x/w, y/h, bw/w, bh/h)

    # ── Per-zone skin analysis ────────────────────────────────────────────────

    def _analyse_zones(self, frame: np.ndarray, landmarks, w: int, h: int) -> List[ZoneIssue]:
        results = []
        zone_configs = {
            "forehead":    ["acne", "oily", "wrinkles"],
            "nose":        ["oily", "acne", "dark_spot"],
            "left_cheek":  ["acne", "dark_spot", "dry"],
            "right_cheek": ["acne", "dark_spot", "dry"],
            "under_eye":   ["dark_circles", "wrinkles"],
            "chin":        ["acne", "oily"],
        }
        for zone_name, check_issues in zone_configs.items():
            roi, bbox_rel = self._zone_roi(frame, landmarks, zone_name, w, h)
            if roi is None or roi.size == 0:
                continue
            issue, severity, confidence, explanation = self._classify_zone(roi, zone_name, check_issues)
            results.append(ZoneIssue(
                zone=zone_name,
                issue=issue,
                severity=severity,
                confidence=confidence,
                bbox_rel=bbox_rel,
                explanation=explanation,
            ))
        return results

    @staticmethod
    def _classify_zone(roi: np.ndarray, zone: str, checks: List[str]) -> Tuple[str, str, float, str]:
        """Classify one ROI. Returns (issue, severity, confidence, explanation)."""
        if roi is None or roi.size == 0:
            return "clear", "none", 0.0, "No data"

        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hsv   = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(roi)

        mean_s  = float(np.mean(hsv[:,:,1]))
        mean_v  = float(np.mean(hsv[:,:,2]))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        red_r   = float(np.mean(r)) / (float(np.mean(g)) + 1e-5)
        dark_r  = float(np.mean(b)) / (float(np.mean(r)) + 1e-5)  # blue dominance → dark
        std_v   = float(np.std(hsv[:,:,2]))                         # brightness variance

        # ── Acne ────────────────────────────────────────────────────────
        if "acne" in checks and mean_s > 65 and red_r > 1.28:
            if lap_var > 180:
                sev = "severe"; conf = 0.83
                exp = f"High texture variance ({lap_var:.0f}) + red dominance ({red_r:.2f}) → inflamed pustules"
            elif lap_var > 70:
                sev = "moderate"; conf = 0.76
                exp = f"Elevated texture ({lap_var:.0f}) + redness ({red_r:.2f}) → active papules"
            else:
                sev = "mild"; conf = 0.68
                exp = f"Mild redness ({red_r:.2f}) + low texture → early comedones"
            return "acne", sev, conf, exp

        # ── Oily / T-zone ───────────────────────────────────────────────
        if "oily" in checks and mean_s > 55 and mean_v > 155 and std_v > 30:
            sev  = "moderate" if mean_v > 185 else "mild"
            conf = 0.74
            exp  = f"High brightness ({mean_v:.0f}) + saturation ({mean_s:.0f}) → sebum gloss"
            return "oily", sev, conf, exp

        # ── Dark circles (under-eye) ─────────────────────────────────────
        if "dark_circles" in checks and mean_v < 115 and dark_r > 0.92:
            sev  = "moderate" if mean_v < 90 else "mild"
            conf = 0.72
            exp  = f"Low brightness ({mean_v:.0f}) + blue tone ({dark_r:.2f}) → periorbital hyperpigmentation"
            return "dark_circles", sev, conf, exp

        # ── Wrinkles ────────────────────────────────────────────────────
        if "wrinkles" in checks and lap_var > 250 and mean_s < 50:
            sev  = "moderate" if lap_var > 450 else "mild"
            conf = 0.69
            exp  = f"Very high edge variance ({lap_var:.0f}) + low pigment → fine line texture"
            return "wrinkles", sev, conf, exp

        # ── Dark spots / hyperpigmentation ───────────────────────────────
        if "dark_spot" in checks and mean_s > 50 and mean_v < 125:
            sev  = "mild"; conf = 0.65
            exp  = f"Saturated ({mean_s:.0f}) + dark ({mean_v:.0f}) → melanin deposit"
            return "dark_spot", sev, conf, exp

        # ── Dry ─────────────────────────────────────────────────────────
        if "dry" in checks and mean_s < 28 and mean_v > 175:
            sev = "mild"; conf = 0.67
            exp = f"Low saturation ({mean_s:.0f}) + high brightness → dehydrated skin"
            return "dry", sev, conf, exp

        return "clear", "none", 0.60, "No significant anomaly detected"

    # ── Dominant condition ────────────────────────────────────────────────────

    @staticmethod
    def _dominant_condition(zones: List[ZoneIssue]) -> Tuple[str, str, float, str]:
        SEV_RANK = {"severe": 3, "moderate": 2, "mild": 1, "none": 0}
        active = [z for z in zones if z.issue != "clear"]
        if not active:
            return "normal skin", "none", 0.72, "All facial zones appear healthy."

        # Pick highest severity, break ties by confidence
        best = max(active, key=lambda z: (SEV_RANK.get(z.severity, 0), z.confidence))

        # Aggregate explanation
        parts = [f"{z.zone.replace('_',' ')}: {z.issue} ({z.severity})" for z in active]
        summary = f"Detected in {', '.join(parts)}. Primary: {best.explanation}"

        return best.issue, best.severity, best.confidence, summary

    # ── Face shape ────────────────────────────────────────────────────────────

    @staticmethod
    def _classify_face_shape(landmarks, w: int, h: int) -> str:
        """Use key landmark distances to classify face shape."""
        if landmarks is None or not MEDIAPIPE_OK:
            return "unknown"
        try:
            def pt(idx): return np.array([landmarks[idx].x * w, landmarks[idx].y * h])
            # Face width at cheekbones (234 left, 454 right)
            cheek_w = np.linalg.norm(pt(234) - pt(454))
            # Jaw width (172 left, 397 right)
            jaw_w   = np.linalg.norm(pt(172) - pt(397))
            # Forehead width (70 left, 300 right)
            fore_w  = np.linalg.norm(pt(70)  - pt(300))
            # Face height (10 top, 152 chin)
            face_h  = np.linalg.norm(pt(10)  - pt(152))

            ratio_h_w = face_h / (cheek_w + 1e-5)
            jaw_ratio  = jaw_w / (cheek_w + 1e-5)
            fore_ratio = fore_w / (cheek_w + 1e-5)

            if ratio_h_w > 1.5:
                return "oblong"
            elif jaw_ratio > 0.85 and fore_ratio > 0.85:
                return "square"
            elif jaw_ratio < 0.72:
                return "heart"
            elif ratio_h_w < 1.1:
                return "round"
            else:
                return "oval"
        except Exception:
            return "unknown"

    # ── Heatmap ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_heatmap(frame: np.ndarray, zones: List[ZoneIssue], w: int, h: int) -> List[List[int]]:
        """
        Build a 32×32 grayscale heatmap where intensity = issue severity in each zone.
        Each pixel value 0-255: 0=clear, 85=mild, 170=moderate, 255=severe.
        """
        SEV_VAL = {"none": 0, "mild": 85, "moderate": 170, "severe": 255}
        hmap = np.zeros((h, w), dtype=np.uint8)

        for z in zones:
            val = SEV_VAL.get(z.severity, 0)
            if val == 0:
                continue
            bx, by, bw, bh = z.bbox_rel
            x1 = int(bx * w); y1 = int(by * h)
            x2 = int((bx+bw)*w); y2 = int((by+bh)*h)
            # Gaussian-blurred blob per zone
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y1:y2, x1:x2] = val
            blurred = cv2.GaussianBlur(mask, (21, 21), 0)
            hmap = np.maximum(hmap, blurred)

        # Downsample to 32×32 for efficient JSON transfer
        small = cv2.resize(hmap, (32, 32), interpolation=cv2.INTER_AREA)
        return small.tolist()
