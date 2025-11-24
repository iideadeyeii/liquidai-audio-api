#!/usr/bin/env python3
"""
LiquidAI Audio API - FastAPI Service
Speech-to-Text, Text-to-Speech, and Conversation API

Port: 5006 (configurable via API_PORT env var)
GPU: Configurable via CUDA_VISIBLE_DEVICES
Storage: Configurable via STORAGE_BASE env var
"""

import os
import sys
import json
import uuid
import base64
import shutil
import torch
import torchaudio
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

from liquid_audio import LFM2AudioModel, LFM2AudioProcessor, ChatState

# ============================================================================
# Configuration
# ============================================================================

STORAGE_BASE = Path(os.getenv("STORAGE_BASE", "./data"))
TEMP_DIR = STORAGE_BASE / "temp"  # Use same filesystem to avoid cross-device issues
TEMP_DIR.mkdir(parents=True, exist_ok=True)

GPU_DEVICE = 0  # Physical GPU 0 (single GPU system)
MODEL_NAME = "LiquidAI/LFM2-Audio-1.5B"
SAMPLE_RATE = 16000  # Standard for speech

# Global model and processor
model = None
processor = None
device = None

# ============================================================================
# Startup/Shutdown
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown"""
    global model, processor, device

    print("="*60)
    print("LiquidAI Audio API Starting...")
    print("="*60)

    # Check GPU
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        sys.exit(1)

    device = torch.device(f"cuda:{GPU_DEVICE}")
    torch.cuda.set_device(GPU_DEVICE)

    print(f"GPU: {torch.cuda.get_device_name(GPU_DEVICE)}")
    print(f"VRAM: {torch.cuda.get_device_properties(GPU_DEVICE).total_memory / 1024**3:.1f} GB")

    # Load model and processor
    print(f"\nLoading {MODEL_NAME}...")
    try:
        processor = LFM2AudioProcessor.from_pretrained(MODEL_NAME)
        model = LFM2AudioModel.from_pretrained(
            MODEL_NAME,
            dtype=torch.bfloat16,
            device=device,
        ).eval()
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        sys.exit(1)

    # Ensure storage directories exist
    STORAGE_BASE.mkdir(parents=True, exist_ok=True)

    print(f"\nStorage: {STORAGE_BASE}")
    print(f"Port: 5006")
    print("="*60)
    print("✅ API Ready")
    print("="*60)

    yield

    print("\n" + "="*60)
    print("Shutting down...")
    print("="*60)

# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="LiquidAI Audio API",
    description="Speech-to-Text, Text-to-Speech, and Conversation API powered by LFM2-Audio-1.5B",
    version="1.0.0",
    lifespan=lifespan
)

# ============================================================================
# Models
# ============================================================================

class TranscriptionRequest(BaseModel):
    text_prompt: Optional[str] = "Transcribe the audio."
    max_tokens: int = 256

class SynthesisRequest(BaseModel):
    text: str
    max_tokens: int = 512

class ConversationRequest(BaseModel):
    system_prompt: Optional[str] = "Respond with short text."
    max_tokens: int = 128

class TranscriptionResponse(BaseModel):
    id: str
    timestamp: str
    text: str
    audio_duration: float
    inference_time: float
    tokens_generated: int

class SynthesisResponse(BaseModel):
    id: str
    timestamp: str
    audio_path: str
    text: str
    inference_time: float
    tokens_generated: int
    audio: Optional[str] = None  # Base64-encoded audio data

class ConversationResponse(BaseModel):
    id: str
    timestamp: str
    text_response: Optional[str]
    audio_response_path: Optional[str]
    inference_time: float
    tokens_generated: int
    audio: Optional[str] = None  # Base64-encoded audio data

# ============================================================================
# Helper Functions
# ============================================================================

def get_daily_dir() -> Path:
    """Get today's storage directory"""
    today = datetime.now().strftime("%Y-%m-%d")
    daily_dir = STORAGE_BASE / today
    daily_dir.mkdir(parents=True, exist_ok=True)
    (daily_dir / "raw").mkdir(exist_ok=True)
    (daily_dir / "processed").mkdir(exist_ok=True)
    return daily_dir

def save_jsonl_log(data: dict, log_type: str):
    """Save request/response to JSONL log"""
    daily_dir = get_daily_dir()
    log_file = daily_dir / f"{log_type}.jsonl"

    with open(log_file, 'a') as f:
        f.write(json.dumps(data) + '\n')

def load_audio_file(file_path: Path) -> tuple[torch.Tensor, int]:
    """Load audio file and convert to tensor"""
    # Load audio with librosa
    audio_data, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)

    # Convert to torch tensor [channels, samples]
    audio_tensor = torch.from_numpy(audio_data).unsqueeze(0).to(device)

    return audio_tensor, sr

def decode_tokens(tokens: List[torch.Tensor]) -> tuple[str, List[torch.Tensor]]:
    """Decode tokens into text and audio components"""
    print(f"[DEBUG] decode_tokens called with {len(tokens)} tokens")
    text_parts = []
    audio_tokens = []

    for i, token in enumerate(tokens):
        if i < 10 or i >= len(tokens) - 5:  # Log first 10 and last 5 tokens only
            print(f"[DEBUG] Token {i}: shape={token.shape}, dtype={token.dtype}, numel={token.numel()}")

        if token.numel() == 1:
            # Text token - use processor.text.decode() as per official docs
            try:
                decoded = processor.text.decode(token)
                if i < 10 or i >= len(tokens) - 5:
                    print(f"[DEBUG] Text token {i}: repr={repr(decoded)}, len={len(decoded)}, stripped={len(decoded.strip())}")
                if decoded.strip():
                    text_parts.append(decoded)
            except Exception as e:
                print(f"[ERROR] Failed to decode token {i}: {e}")
        else:
            # Audio token (8 codebooks)
            if i < 10 or i >= len(tokens) - 5:
                print(f"[DEBUG] Audio token {i} detected")
            audio_tokens.append(token)

    text = ''.join(text_parts).strip()
    print(f"[DEBUG] decode_tokens result: text='{text}', audio_tokens={len(audio_tokens)}")
    return text, audio_tokens

def save_audio_tokens(audio_tokens: List[torch.Tensor], output_path: Path) -> Optional[bytes]:
    """
    Save audio tokens to WAV file using Mimi decoder
    Returns: Audio bytes (for API response) or None if failed
    """
    print(f"[DEBUG] save_audio_tokens called with {len(audio_tokens) if audio_tokens else 0} tokens")

    if not audio_tokens:
        print("[DEBUG] No audio tokens, returning None")
        return None

    try:
        print(f"[DEBUG] Attempting Mimi decode, stacking {len(audio_tokens)-1} tokens")
        # Stack tokens and decode using Mimi (from HuggingFace docs)
        # Format: (batch=1, num_codebooks=8, sequence_length)
        mimi_codes = torch.stack(audio_tokens[:-1], 1).unsqueeze(0)
        print(f"[DEBUG] Mimi codes shape: {mimi_codes.shape}")

        with torch.no_grad():
            waveform = processor.mimi.decode(mimi_codes)[0]
        print(f"[DEBUG] Waveform decoded, shape: {waveform.shape}")

        # Save using torchaudio at 24kHz (Mimi's sample rate)
        torchaudio.save(str(output_path), waveform.cpu(), 24000)
        print(f"[DEBUG] Audio saved to {output_path}")

        # Read back the audio file and return bytes
        with open(output_path, 'rb') as f:
            audio_bytes = f.read()
        print(f"[DEBUG] Read {len(audio_bytes)} bytes from {output_path}")
        return audio_bytes

    except Exception as e:
        print(f"[ERROR] Error decoding audio tokens: {e}")
        import traceback
        traceback.print_exc()
        # Fallback: create silent audio placeholder
        duration = len(audio_tokens) * 0.02
        samples = int(duration * SAMPLE_RATE)
        audio_data = np.zeros(samples, dtype=np.float32)
        sf.write(output_path, audio_data, SAMPLE_RATE)
        print(f"[DEBUG] Created fallback silent audio at {output_path}")

        # Read fallback audio
        try:
            with open(output_path, 'rb') as f:
                fallback_bytes = f.read()
            print(f"[DEBUG] Read {len(fallback_bytes)} fallback bytes")
            return fallback_bytes
        except Exception as e2:
            print(f"[ERROR] Failed to read fallback audio: {e2}")
            return None

# ============================================================================
# Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Service information"""
    return {
        "service": "LiquidAI Audio API",
        "model": MODEL_NAME,
        "version": "1.0.0",
        "endpoints": {
            "transcribe": "POST /transcribe - Audio to text (STT)",
            "synthesize": "POST /synthesize - Text to audio (TTS)",
            "converse": "POST /converse - Speech-to-speech conversation",
            "health": "GET /health - Service health check"
        },
        "capabilities": [
            "Speech-to-Text (ASR)",
            "Text-to-Speech (TTS)",
            "Speech-to-Speech Conversation",
            "Multi-modal interleaved generation"
        ]
    }

@app.get("/health")
async def health():
    """Health check with GPU status"""
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    gpu_info = {
        "name": torch.cuda.get_device_name(GPU_DEVICE),
        "memory_allocated_gb": torch.cuda.memory_allocated(GPU_DEVICE) / 1024**3,
        "memory_reserved_gb": torch.cuda.memory_reserved(GPU_DEVICE) / 1024**3,
        "memory_total_gb": torch.cuda.get_device_properties(GPU_DEVICE).total_memory / 1024**3,
    }

    storage_writable = os.access(STORAGE_BASE, os.W_OK)

    return {
        "status": "healthy",
        "model_loaded": True,
        "gpu": gpu_info,
        "storage": {
            "path": str(STORAGE_BASE),
            "writable": storage_writable
        }
    }

@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe(
    audio: UploadFile = File(...),
    text_prompt: str = Form("Transcribe the audio."),
    max_tokens: int = Form(256)
):
    """
    Transcribe audio to text (Speech-to-Text / ASR)

    - **audio**: Audio file (wav, mp3, ogg, flac)
    - **text_prompt**: System prompt for transcription
    - **max_tokens**: Maximum tokens to generate
    """
    import time

    request_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()

    # Save uploaded file
    daily_dir = get_daily_dir()
    temp_path = TEMP_DIR / f"{request_id}_{audio.filename}"

    with open(temp_path, 'wb') as f:
        content = await audio.read()
        f.write(content)

    try:
        # Load audio
        audio_tensor, sr = load_audio_file(temp_path)
        audio_duration = audio_tensor.shape[1] / sr

        # Save to daily storage (use shutil.move for cross-device compatibility)
        stored_path = daily_dir / "raw" / f"{request_id}_{audio.filename}"
        shutil.move(str(temp_path), str(stored_path))

        # Prepare chat - use official LiquidAI ASR pattern
        chat = ChatState(processor)
        chat.new_turn("system")
        chat.add_text("Perform ASR.")  # Official prompt for ASR
        chat.end_turn()

        chat.new_turn("user")
        chat.add_audio(audio_tensor, sampling_rate=sr)
        chat.end_turn()

        chat.new_turn("assistant")

        # Generate transcription
        start_time = time.time()
        outputs = []

        with torch.no_grad():
            for token in model.generate_sequential(**chat, max_new_tokens=max_tokens):
                outputs.append(token)

        inference_time = time.time() - start_time

        # Decode text
        text, _ = decode_tokens(outputs)

        # Log to JSONL
        log_data = {
            "id": request_id,
            "timestamp": timestamp,
            "type": "transcription",
            "audio_file": audio.filename,
            "audio_duration": audio_duration,
            "text_prompt": text_prompt,
            "transcription": text,
            "inference_time": inference_time,
            "tokens_generated": len(outputs),
            "max_tokens": max_tokens
        }
        save_jsonl_log(log_data, "transcriptions")

        return TranscriptionResponse(
            id=request_id,
            timestamp=timestamp,
            text=text,
            audio_duration=audio_duration,
            inference_time=inference_time,
            tokens_generated=len(outputs)
        )

    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/synthesize", response_model=SynthesisResponse)
async def synthesize(
    text: str = Form(...),
    max_tokens: int = Form(512)
):
    """
    Synthesize speech from text (Text-to-Speech / TTS)

    - **text**: Text to synthesize
    - **max_tokens**: Maximum tokens to generate
    """
    import time

    request_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()

    try:
        # Prepare chat for TTS
        chat = ChatState(processor)
        chat.new_turn("system")
        chat.add_text("Perform TTS.")
        chat.end_turn()  # ✅ Fix #7: Added missing end_turn()

        chat.new_turn("user")
        chat.add_text(text)
        chat.end_turn()  # ✅ Fix #7: Added missing end_turn()

        chat.new_turn("assistant")  # ✅ Fix #7: Added missing assistant turn

        # Generate audio
        start_time = time.time()
        audio_tokens = []
        total_tokens_seen = 0  # Debug counter

        with torch.no_grad():
            for token in model.generate_sequential(**chat, max_new_tokens=max_tokens,
                                                   audio_temperature=0.8, audio_top_k=64):
                total_tokens_seen += 1
                # Debug: Log first few tokens
                if total_tokens_seen <= 5:
                    print(f"[TTS DEBUG] Token {total_tokens_seen}: shape={token.shape}, numel={token.numel()}, dtype={token.dtype}", flush=True)

                if token.numel() > 1:  # Only collect audio tokens (8 codebooks)
                    audio_tokens.append(token)

        # Debug: Log token generation summary
        print(f"[TTS DEBUG] Generation Summary: total_tokens={total_tokens_seen}, audio_tokens_collected={len(audio_tokens)}, inference_time={time.time() - start_time:.2f}s", flush=True)

        inference_time = time.time() - start_time

        # Save audio
        daily_dir = get_daily_dir()
        audio_path = daily_dir / "processed" / f"{request_id}_synthesis.wav"
        audio_bytes = save_audio_tokens(audio_tokens, audio_path)

        # Base64 encode audio for JSON response
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8') if audio_bytes else None

        # Log to JSONL
        log_data = {
            "id": request_id,
            "timestamp": timestamp,
            "type": "synthesis",
            "input_text": text,
            "output_audio": str(audio_path),
            "inference_time": inference_time,
            "tokens_generated": len(audio_tokens),
            "max_tokens": max_tokens
        }
        save_jsonl_log(log_data, "synthesis")

        return SynthesisResponse(
            id=request_id,
            timestamp=timestamp,
            audio_path=str(audio_path),
            text=text,
            inference_time=inference_time,
            tokens_generated=len(audio_tokens),
            audio=audio_base64
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/converse", response_model=ConversationResponse)
async def converse(
    audio: UploadFile = File(...),
    system_prompt: str = Form("Respond with short text."),
    max_tokens: int = Form(128)
):
    """
    Speech-to-speech conversation

    - **audio**: Input audio file
    - **system_prompt**: System instruction for response
    - **max_tokens**: Maximum tokens to generate
    """
    import time

    request_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()

    # Save uploaded file
    daily_dir = get_daily_dir()
    temp_path = TEMP_DIR / f"{request_id}_{audio.filename}"

    with open(temp_path, 'wb') as f:
        content = await audio.read()
        f.write(content)

    try:
        # Load audio
        audio_tensor, sr = load_audio_file(temp_path)

        # Save to daily storage (use shutil.move for cross-device compatibility)
        stored_path = daily_dir / "raw" / f"{request_id}_{audio.filename}"
        shutil.move(str(temp_path), str(stored_path))

        # Prepare chat for conversation
        chat = ChatState(processor)
        chat.new_turn("system")
        chat.add_text(system_prompt)
        chat.new_turn("user")
        chat.add_audio(audio_tensor, sampling_rate=sr)

        # Generate response (interleaved mode for conversation)
        start_time = time.time()
        outputs = []

        with torch.no_grad():
            for token in model.generate_interleaved(**chat, max_new_tokens=max_tokens):
                outputs.append(token)

        inference_time = time.time() - start_time

        # Decode response
        response_text, audio_tokens = decode_tokens(outputs)

        # Save audio response if generated
        audio_response_path = None
        audio_bytes = None
        if audio_tokens:
            audio_response_path = daily_dir / "processed" / f"{request_id}_response.wav"
            audio_bytes = save_audio_tokens(audio_tokens, audio_response_path)

        # Base64 encode audio for JSON response
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8') if audio_bytes else None

        # Log to JSONL
        log_data = {
            "id": request_id,
            "timestamp": timestamp,
            "type": "conversation",
            "input_audio": audio.filename,
            "system_prompt": system_prompt,
            "response_text": response_text,
            "response_audio": str(audio_response_path) if audio_response_path else None,
            "inference_time": inference_time,
            "tokens_generated": len(outputs),
            "max_tokens": max_tokens
        }
        save_jsonl_log(log_data, "conversations")

        return ConversationResponse(
            id=request_id,
            timestamp=timestamp,
            text_response=response_text if response_text else None,
            audio_response_path=str(audio_response_path) if audio_response_path else None,
            inference_time=inference_time,
            tokens_generated=len(outputs),
            audio=audio_base64
        )

    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/logs/{log_type}")
async def get_logs(log_type: str, date: Optional[str] = None):
    """
    Get JSONL logs

    - **log_type**: transcriptions, synthesis, or conversations
    - **date**: Optional date (YYYY-MM-DD), defaults to today
    """
    if log_type not in ["transcriptions", "synthesis", "conversations"]:
        raise HTTPException(status_code=400, detail="Invalid log type")

    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")

    log_file = STORAGE_BASE / date / f"{log_type}.jsonl"

    if not log_file.exists():
        return {"logs": [], "count": 0, "date": date}

    logs = []
    with open(log_file, 'r') as f:
        for line in f:
            logs.append(json.loads(line))

    return {"logs": logs, "count": len(logs), "date": date}

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    # Verify CUDA_VISIBLE_DEVICES is set
    cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_devices != "0":
        print("⚠️  Warning: CUDA_VISIBLE_DEVICES should be set to 0")
        print("   Run: CUDA_VISIBLE_DEVICES=0 python liquid_audio_api.py")

    uvicorn.run(
        "liquid_audio_api:app",
        host="0.0.0.0",
        port=5006,
        log_level="info"
    )
