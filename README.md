# DermAI — Live AI Skin Assistant

Real-time skin analysis directly from your webcam. No image uploads. No video uploads. Pure live-stream analysis.

---

## Architecture

```
Browser
  │
  │  getUserMedia() → video frames every 300ms
  │  Canvas → JPEG base64 → WebSocket
  │
  ▼
FastAPI  /ws/skin-analysis
  │
  ├── websocket_handler.py   ← WS accept / route
  ├── frame_processor.py     ← orchestrator (rate-gate + logic)
  ├── cv_model_service.py    ← MediaPipe face + skin classifier
  ├── cache_service.py       ← similarity gate + TTL cache
  └── groq_service.py        ← Groq LLM (mixtral-8x7b-32768)
```

### Processing pipeline

```
Frame (JPEG bytes)
  │
  ├─ Rate gate: max 3 FPS processed
  ├─ Similarity check: skip near-identical frames
  │
  ├─ CVModelService
  │    ├─ Decode → resize 224×224
  │    ├─ MediaPipe face detection
  │    └─ Skin classifier (colour + texture features)
  │         → condition, severity, confidence
  │
  └─ GroqService  (every 2–3 s OR on condition change)
       └─ mixtral-8x7b-32768
            → refined condition + actionable advice + urgency
```

---

## Quick Start

### 1. Local (bare-metal)

```bash
cd backend
pip install -r requirements.txt

export GROQ_API_KEY=gsk_...   # optional but recommended
uvicorn websocket_handler:app --host 0.0.0.0 --port 8000 --reload
```

Then open `frontend/index.html` in your browser  
*(or visit `http://localhost:8000` if you serve it via FastAPI's static mount).*

### 2. Docker Compose

```bash
GROQ_API_KEY=gsk_... docker compose up --build
```

Open `http://localhost:8000`.

---

## Files

| File | Purpose |
|------|---------|
| `backend/websocket_handler.py` | FastAPI app + WebSocket endpoint |
| `backend/frame_processor.py`   | Pipeline orchestrator |
| `backend/cv_model_service.py`  | MediaPipe face detection + skin analysis |
| `backend/groq_service.py`      | Groq LLM integration |
| `backend/cache_service.py`     | Frame similarity + result caching |
| `frontend/index.html`          | Single-file browser UI |

---

## Performance Targets

| Metric | Target |
|--------|--------|
| Frame capture interval | 300 ms (browser) |
| Max frames processed | 3 FPS (server) |
| Groq call frequency | Every 2.5 s or on condition change |
| Frame similarity skip | < 5 px MAD → skip |
| Result TTL cache | 1.5 s |

---

## Extending the CV model

`cv_model_service.py` contains a rule-based `_classify_skin()` method that uses colour statistics and texture analysis. To upgrade:

```python
# Drop in YOLOv8-nano
from ultralytics import YOLO
model = YOLO("yolov8n-cls.pt")

def _classify_skin(self, roi):
    results = model(roi, verbose=False)
    ...
```

or MobileNetV3 via TFLite / ONNX Runtime for sub-5 ms inference.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(empty)* | Groq API key — falls back to static advice if unset |

---

## Detected Conditions

- Normal skin
- Acne (mild / moderate / severe)
- Dry skin
- Oily skin
- Redness / irritation
- Hyperpigmentation

> **Disclaimer:** This tool is for informational purposes only and is not a substitute for professional medical advice.
