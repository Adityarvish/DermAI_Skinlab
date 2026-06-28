"""
websocket_handler.py
--------------------
FastAPI application with:
  • WebSocket endpoint  /ws/skin-analysis
  • Health check        GET /health
  • Static frontend     GET /

Run with:
    uvicorn websocket_handler:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import base64
import json
import logging
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from frame_processor import FrameProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("websocket_handler")

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="Live AI Skin Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ── Connection manager ────────────────────────────────────────────────────────
class ConnectionManager:
    def __init__(self):
        self._active: dict[str, WebSocket] = {}

    async def connect(self, ws: WebSocket, client_id: str):
        await ws.accept()
        self._active[client_id] = ws
        logger.info("Client connected: %s  (total: %d)", client_id, len(self._active))

    def disconnect(self, client_id: str):
        self._active.pop(client_id, None)
        logger.info("Client disconnected: %s  (remaining: %d)", client_id, len(self._active))

    async def send_json(self, ws: WebSocket, data: dict):
        try:
            await ws.send_json(data)
        except Exception:
            pass


manager = ConnectionManager()


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "service": "Live AI Skin Assistant"}


@app.get("/", response_class=HTMLResponse)
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return index.read_text(encoding="utf-8")
    return HTMLResponse("<h1>Skin Assistant API running. Open the frontend.</h1>")


@app.websocket("/ws/skin-analysis")
async def skin_analysis_ws(websocket: WebSocket):
    """
    WebSocket protocol
    ------------------
    Client → Server:
        JSON  { "type": "frame", "data": "<base64-jpeg>" }
        JSON  { "type": "ping" }

    Server → Client:
        JSON  { "condition": "...", "severity": "...", "confidence": 0.82,
                "advice": "...", "face_detected": true, "urgency": "low",
                "source": "live|cache|similar_frame", "timestamp": 1234567890 }
        JSON  { "type": "pong" }
        JSON  { "type": "error", "message": "..." }
    """
    client_id = f"client-{id(websocket)}"
    await manager.connect(websocket, client_id)

    processor = FrameProcessor(groq_api_key=os.getenv("GROQ_API_KEY"))

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)

            if msg.get("type") == "ping":
                await manager.send_json(websocket, {"type": "pong"})
                continue

            if msg.get("type") != "frame":
                continue

            b64_data = msg.get("data", "")
            if not b64_data:
                continue

            # Strip optional data-URI prefix
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]

            try:
                jpeg_bytes = base64.b64decode(b64_data)
            except Exception:
                await manager.send_json(
                    websocket, {"type": "error", "message": "Invalid base64 frame"}
                )
                continue

            result = await processor.process(jpeg_bytes)
            await manager.send_json(websocket, result)

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.exception("Unexpected error for %s: %s", client_id, exc)
        try:
            await manager.send_json(
                websocket, {"type": "error", "message": str(exc)}
            )
        except Exception:
            pass
    finally:
        manager.disconnect(client_id)
        await processor.close()
