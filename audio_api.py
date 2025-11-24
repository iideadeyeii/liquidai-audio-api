#!/usr/bin/env python3
"""
Speech API - Enhanced STT Service
FastAPI service providing batch and streaming speech-to-text
with speaker diarization, VAD, and translation support

Pattern: Mirrors Vision Caption API architecture
GPU: Configurable via CUDA_VISIBLE_DEVICES
Storage: Configurable via STORAGE_BASE env var
"""
import os
import sys
import logging
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import shutil

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from dotenv import load_dotenv
import asyncio

# Load environment variables FIRST
load_dotenv()

# Set CUDA device BEFORE any CUDA imports (ComfyUI pattern)
GPU_DEVICE = os.getenv("GPU_DEVICE", "cuda:1")
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_DEVICE.split(":")[-1]

# Add models directory to path
sys.path.insert(0, str(Path(__file__).parent))

from models.stt_model import get_stt_model

# Try to import streaming STT (optional)
try:
    from models.streaming_stt import get_streaming_stt, STREAMING_AVAILABLE
except ImportError:
    STREAMING_AVAILABLE = False
    logger.warning("Streaming STT not available - install whisper-streaming to enable")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Speech API",
    description="Enhanced STT service with speaker diarization, VAD, and streaming support",
    version="1.0.0"
)

# Mount static files for web interface
static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/ui", StaticFiles(directory=str(static_path), html=True), name="static")

# Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "5006"))
GPU_DEVICE = os.getenv("GPU_DEVICE", "cuda:1")
STORAGE_BASE = Path(os.getenv("STORAGE_BASE", "./data"))
MODEL_BASE = Path(os.getenv("MODEL_BASE", "./models/cache"))
STT_MODEL = os.getenv("STT_MODEL", "large-v3")
STT_ENABLE_DIARIZATION = os.getenv("STT_ENABLE_DIARIZATION", "true").lower() == "true"
STT_ENABLE_VAD = os.getenv("STT_ENABLE_VAD", "true").lower() == "true"

# Global model instance
stt_model = None


def get_daily_storage_path() -> Path:
    """Get today's storage directory"""
    today = datetime.now().strftime("%Y-%m-%d")
    daily_path = STORAGE_BASE / today
    daily_path.mkdir(parents=True, exist_ok=True)
    (daily_path / "raw").mkdir(exist_ok=True)
    return daily_path


def save_jsonl(data: Dict[str, Any], filename: str):
    """Append data to JSONL file"""
    daily_path = get_daily_storage_path()
    jsonl_path = daily_path / filename

    with open(jsonl_path, 'a') as f:
        f.write(json.dumps(data) + '\n')


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global stt_model

    logger.info("=" * 60)
    logger.info("Speech API - Starting Up")
    logger.info("=" * 60)

    # Create storage directories
    STORAGE_BASE.mkdir(parents=True, exist_ok=True)
    get_daily_storage_path()

    # Initialize STT model
    logger.info("Loading STT model...")
    stt_model = get_stt_model(
        model_name=STT_MODEL,
        device=GPU_DEVICE,
        model_path=str(MODEL_BASE / "whisper"),
        enable_diarization=STT_ENABLE_DIARIZATION,
        enable_vad=STT_ENABLE_VAD,
    )

    logger.info("=" * 60)
    logger.info(" Speech API Ready!")
    logger.info(f"   Listening on http://{API_HOST}:{API_PORT}")
    logger.info(f"   STT Model: {STT_MODEL}")
    logger.info(f"   GPU: {GPU_DEVICE}")
    logger.info(f"   Storage: {STORAGE_BASE}")
    logger.info("=" * 60)


@app.get("/")
async def root():
    """Service information"""
    return {
        "service": "Speech API",
        "version": "1.0.0",
        "status": "operational",
        "gpu": "GPU 1",
        "capabilities": {
            "stt": {
                "batch": True,
                "streaming": STREAMING_AVAILABLE,
                "diarization": False,  # TODO: pyannote.audio
                "vad": STT_ENABLE_VAD,
                "translation": True,
            },
            "tts": {
                "enabled": False,
                "reason": "Separate project"
            }
        },
        "endpoints": {
            "batch_stt": "POST /stt",
            "streaming_stt": "WebSocket /ws/stt" if STREAMING_AVAILABLE else "WebSocket /ws/stt (not available)",
            "health": "GET /health",
        }
    }


@app.get("/health")
async def health_check():
    """Health check with detailed status"""
    import torch

    try:
        # Get model info
        model_info = stt_model.get_model_info() if stt_model else {}

        # Check storage
        daily_path = get_daily_storage_path()
        storage_writable = os.access(daily_path, os.W_OK)

        return {
            "status": "healthy" if stt_model and storage_writable else "degraded",
            "gpu_id": 1,
            "gpu_available": torch.cuda.is_available(),
            "gpu_vram_used_mb": model_info.get("vram_allocated_mb", 0),
            "gpu_vram_total_mb": 100224,  # 97GB (approx)
            "models_loaded": {
                "stt": stt_model is not None,
                "tts": False,
            },
            "stt_model": model_info,
            "storage": {
                "writable": storage_writable,
                "path": str(daily_path),
            },
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
            }
        )


@app.post("/stt")
async def transcribe_audio(
    file: UploadFile = File(...),
    mode: str = Form("command"),
    language: str = Form("auto"),
    enable_diarization: Optional[bool] = Form(None),
    enable_translation: bool = Form(False),
    target_language: Optional[str] = Form(None),
):
    """
    Speech-to-Text transcription (Batch Mode)

    Args:
        file: Audio file (wav/ogg/mp3/flac)
        mode: "command" (fast) or "transcribe" (accurate)
        language: Language code or "auto"
        enable_diarization: Enable speaker identification (optional)
        enable_translation: Enable translation (optional)
        target_language: Target language for translation (optional)

    Returns:
        JSON with transcript, segments, speakers, metadata
    """
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] STT request: {file.filename}, mode={mode}, lang={language}")

    try:
        # Save uploaded file
        daily_path = get_daily_storage_path()
        audio_filename = f"{request_id}_{file.filename}"
        audio_path = daily_path / "raw" / audio_filename

        with open(audio_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        file_size = os.path.getsize(audio_path)
        logger.info(f"[{request_id}] Saved audio: {audio_path} ({file_size} bytes)")

        # Transcribe
        result = stt_model.transcribe(
            str(audio_path),
            mode=mode,
            language=language,
            enable_diarization=enable_diarization,
            enable_translation=enable_translation,
            target_language=target_language,
        )

        # Build response
        response = {
            "success": True,
            "id": request_id,
            "text": result["text"],
            "language": result["language"],
            "confidence": result["confidence"],
            "segments": result["segments"],
            "speakers": result["speakers"],
            "duration": result["segments"][-1]["end"] if result["segments"] else 0,
            "latency_ms": result["latency_ms"],
            "mode": mode,
            "model": result["model"],
            "engine": result["engine"],
            "features": result["features"],
            "audio_path": str(audio_path),
            "filename": file.filename,
            "size": file_size,
            "timestamp": datetime.now().isoformat(),
        }

        # Log to JSONL
        save_jsonl(response, "transcripts.jsonl")

        logger.info(f"[{request_id}]  Success: {result['latency_ms']}ms")
        logger.info(f"[{request_id}] Text: {result['text'][:100]}...")

        return response

    except Exception as e:
        logger.error(f"[{request_id}] L Error: {e}")
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail={
                "success": False,
                "id": request_id,
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
            }
        )


@app.get("/transcriptions")
async def list_transcriptions(limit: int = 50, date: Optional[str] = None):
    """
    List recent transcriptions

    Args:
        limit: Maximum number of transcriptions to return
        date: Filter by date (YYYY-MM-DD format), defaults to today

    Returns:
        JSON array of transcription metadata
    """
    try:
        # Use today's date if not specified
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        daily_path = STORAGE_BASE / date
        jsonl_path = daily_path / "transcripts.jsonl"

        if not jsonl_path.exists():
            return {
                "date": date,
                "count": 0,
                "transcriptions": [],
                "message": f"No transcriptions found for {date}"
            }

        # Read JSONL file
        transcriptions = []
        with open(jsonl_path, 'r') as f:
            for line in f:
                if line.strip():
                    transcriptions.append(json.loads(line))

        # Reverse to show newest first, then limit
        transcriptions.reverse()
        transcriptions = transcriptions[:limit]

        return {
            "date": date,
            "count": len(transcriptions),
            "transcriptions": transcriptions,
        }

    except Exception as e:
        logger.error(f"Error listing transcriptions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/transcriptions/{request_id}")
async def get_transcription(request_id: str, date: Optional[str] = None):
    """
    Get specific transcription by ID

    Args:
        request_id: Transcription request ID
        date: Date to search (YYYY-MM-DD), defaults to today

    Returns:
        JSON transcription data
    """
    try:
        # Use today's date if not specified
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        daily_path = STORAGE_BASE / date
        jsonl_path = daily_path / "transcripts.jsonl"

        if not jsonl_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No transcriptions found for {date}"
            )

        # Search JSONL file
        with open(jsonl_path, 'r') as f:
            for line in f:
                if line.strip():
                    transcription = json.loads(line)
                    if transcription.get("id") == request_id or transcription.get("session_id") == request_id:
                        return transcription

        raise HTTPException(
            status_code=404,
            detail=f"Transcription {request_id} not found"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting transcription: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tts")
async def text_to_speech():
    """TTS placeholder endpoint (not yet implemented)"""
    return JSONResponse(
        status_code=501,
        content={
            "success": False,
            "error": "TTS not yet implemented",
            "reason": "TTS separate project",
            "alternative": "Use external TTS service",
            "future": "TTS will be separate API",
        }
    )


@app.websocket("/ws/stt")
async def websocket_stt(websocket: WebSocket):
    """
    WebSocket endpoint for real-time streaming STT

    Protocol:
    - Client sends audio chunks (PCM 16-bit, 16kHz mono)
    - Server sends JSON transcription updates
    - Final transcription sent when connection closes
    """
    if not STREAMING_AVAILABLE:
        await websocket.close(code=1011, reason="Streaming STT not available")
        return

    await websocket.accept()
    session_id = str(uuid.uuid4())
    logger.info(f"[{session_id}] WebSocket STT session started")

    try:
        # Initialize streaming STT
        streaming_stt = get_streaming_stt(
            model_name=STT_MODEL,
            device=GPU_DEVICE,
            language="en",  # TODO: Make configurable
        )

        # Create async generator for audio chunks
        async def audio_generator():
            try:
                while True:
                    data = await websocket.receive_bytes()
                    yield data
            except WebSocketDisconnect:
                logger.info(f"[{session_id}] Client disconnected")
            except Exception as e:
                logger.error(f"[{session_id}] Audio receive error: {e}")
                raise

        # Stream transcription
        async for result in streaming_stt.transcribe_stream(audio_generator(), sample_rate=16000):
            # Send transcription update to client
            await websocket.send_json(result)
            logger.debug(f"[{session_id}] Sent update: {result.get('text', '')[:50]}...")

            # Save final result
            if result.get("is_final"):
                save_jsonl(
                    {
                        "session_id": session_id,
                        "text": result["text"],
                        "segments": result["segments"],
                        "timestamp": datetime.now().isoformat(),
                        "mode": "streaming",
                    },
                    "transcripts.jsonl"
                )

        logger.info(f"[{session_id}] ✅ Streaming session complete")

    except WebSocketDisconnect:
        logger.info(f"[{session_id}] Client disconnected normally")
    except Exception as e:
        logger.error(f"[{session_id}] ❌ Streaming error: {e}")
        import traceback
        traceback.print_exc()
        try:
            await websocket.send_json({"error": str(e)})
        except:
            pass
    finally:
        try:
            await websocket.close()
        except:
            pass


if __name__ == "__main__":
    # Ensure log directory exists
    Path("logs").mkdir(exist_ok=True)

    # Run server
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        log_level="info",
    )
