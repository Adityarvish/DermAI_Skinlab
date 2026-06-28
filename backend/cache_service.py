"""
cache_service.py
----------------
Manages caching of frame analysis results to avoid redundant processing.
Implements frame similarity detection to skip near-duplicate frames.
"""

import time
import hashlib
import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class CachedResult:
    condition: str
    severity: str
    confidence: float
    advice: str
    timestamp: float = field(default_factory=time.time)
    frame_hash: str = ""


class CacheService:
    def __init__(self, ttl_seconds: float = 2.0, similarity_threshold: float = 0.95):
        self.ttl = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self._last_result: Optional[CachedResult] = None
        self._last_frame: Optional[np.ndarray] = None
        self._groq_cache: Dict[str, Any] = {}
        self._groq_last_called: float = 0
        self._groq_cooldown: float = 2.5  # seconds between Groq calls

    def get_cached_result(self) -> Optional[CachedResult]:
        """Return cached result if still valid."""
        if self._last_result is None:
            return None
        age = time.time() - self._last_result.timestamp
        if age < self.ttl:
            return self._last_result
        return None

    def set_result(self, result: CachedResult):
        """Store a new result."""
        self._last_result = result

    def is_similar_frame(self, frame: np.ndarray) -> bool:
        """
        Returns True if the new frame is very similar to the last processed frame.
        Uses mean absolute difference on a downsampled version for speed.
        """
        if self._last_frame is None:
            return False

        # Downsample to 16x16 for ultra-fast comparison
        h, w = frame.shape[:2]
        small_new = frame[::h // 16, ::w // 16, :] if h >= 16 and w >= 16 else frame
        small_old = self._last_frame[::h // 16, ::w // 16, :] if h >= 16 and w >= 16 else self._last_frame

        if small_new.shape != small_old.shape:
            return False

        diff = np.mean(np.abs(small_new.astype(float) - small_old.astype(float)))
        # diff < 5 means ~98% similarity in pixel space
        return diff < 5.0

    def update_last_frame(self, frame: np.ndarray):
        self._last_frame = frame.copy()

    def should_call_groq(self, condition_changed: bool = False) -> bool:
        """Decide whether to invoke Groq LLM."""
        now = time.time()
        time_since_last = now - self._groq_last_called

        if condition_changed and time_since_last > 1.0:
            return True
        if time_since_last >= self._groq_cooldown:
            return True
        return False

    def mark_groq_called(self):
        self._groq_last_called = time.time()

    def get_last_condition(self) -> Optional[str]:
        if self._last_result:
            return self._last_result.condition
        return None

    def compute_frame_hash(self, frame: np.ndarray) -> str:
        """Compute a quick hash of frame for deduplication."""
        # Use a tiny 8x8 grayscale thumbnail
        tiny = frame[::frame.shape[0] // 8, ::frame.shape[1] // 8, 0] if frame.shape[0] >= 8 else frame[:, :, 0]
        return hashlib.md5(tiny.tobytes()).hexdigest()
