"""
TruthLens – FastAPI Backend (No-DB version)
===========================================
Auth and admin endpoints removed.
Detection endpoints work without login.

Start:
    python api.py
Then open:  http://127.0.0.1:8000
"""

import os
import sys
import tempfile
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

app = FastAPI(title="TruthLens API", version="2.0.0")

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serve web UI ──────────────────────────────────────────────────────────────
WEB_DIR = os.path.join(BASE_DIR, "web")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

@app.get("/")
def serve_index():
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


# ── Detection Endpoints ───────────────────────────────────────────────────────

@app.post("/detect/image")
async def detect_image_endpoint(
    file: UploadFile = File(...),
    model: str = Form(default="clip_svm"),
):
    allowed_models = {"clip_svm", "vit", "frequency"}
    if model not in allowed_models:
        raise HTTPException(status_code=400, detail=f"model must be one of {allowed_models}")

    suffix = os.path.splitext(file.filename or ".jpg")[1] or ".jpg"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            contents = await file.read()
            tmp.write(contents)
            tmp_path = tmp.name

        from utils.image_detector import detect_image
        result = detect_image(tmp_path, model)
    except Exception as e:
        traceback.print_exc()
        result = {
            "verdict": "error",
            "confidence": 0.0,
            "model": model,
            "error": str(e),
            "features": {},
        }
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    return JSONResponse(content=result)


@app.post("/detect/audio")
async def detect_audio_endpoint(
    file: UploadFile = File(...),
    model: str = Form(default="mfcc_rf"),
):
    allowed_models = {"mfcc_rf", "spectrogram", "wav2vec"}
    if model not in allowed_models:
        raise HTTPException(status_code=400, detail=f"model must be one of {allowed_models}")

    suffix = os.path.splitext(file.filename or ".wav")[1] or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            contents = await file.read()
            tmp.write(contents)
            tmp_path = tmp.name

        from utils.audio_detector import detect_audio
        result = detect_audio(tmp_path, model)
    except Exception as e:
        traceback.print_exc()
        result = {
            "verdict": "error",
            "confidence": 0.0,
            "model": model,
            "error": str(e),
            "features": {},
        }
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    return JSONResponse(content=result)


# ── Dev server ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("=" * 56)
    print("  TruthLens  –  http://127.0.0.1:8000")
    print("  (No-DB mode — login not required)")
    print("=" * 56)
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
