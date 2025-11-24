#!/usr/bin/env python3
"""
FastRTC Streaming API - WebSocket + WebRTC + Phone Integration
Port: 5011

Mounts the conversation stream on FastAPI with multiple access methods:
- Browser UI: http://localhost:5011/
- WebRTC: POST /stream/webrtc/offer
- WebSocket: WS /stream/websocket/offer
- Phone (Twilio): /stream/telephone/incoming, /stream/telephone/handler
"""

import sys
import os
import numpy as np
import torch
import librosa
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

from fastrtc import Stream, ReplyOnPause

from liquid_audio import LFM2AudioModel, LFM2AudioProcessor, ChatState

# ============================================================================
# Configuration
# ============================================================================

MODEL_NAME = "LiquidAI/LFM2-Audio-1.5B"
SAMPLE_RATE = 16000  # Input sample rate for model
OUTPUT_SAMPLE_RATE = 24000  # Mimi decoder outputs at 24kHz
GPU_DEVICE = 0
API_PORT = 5011

# Global model (loaded once at startup)
model = None
processor = None
device = None

# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="Audio Streaming API",
    description="Real-time audio streaming with WebRTC, WebSocket, and Phone support",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Model Loading
# ============================================================================

def load_model():
    """Load LiquidAI model (called once at startup)"""
    global model, processor, device

    if model is not None:
        return  # Already loaded

    print("=" * 60)
    print("Loading LiquidAI model for streaming API...")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available!")
        sys.exit(1)

    device = torch.device(f"cuda:{GPU_DEVICE}")
    torch.cuda.set_device(GPU_DEVICE)

    print(f"GPU: {torch.cuda.get_device_name(GPU_DEVICE)}")
    print(f"VRAM: {torch.cuda.get_device_properties(GPU_DEVICE).total_memory / 1024**3:.1f} GB")

    processor = LFM2AudioProcessor.from_pretrained(MODEL_NAME)
    model = LFM2AudioModel.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device=device,
    ).eval()

    print("Model loaded!")
    print("=" * 60)

# ============================================================================
# Transcription (STT)
# ============================================================================

def transcribe_audio(audio_tuple) -> str:
    """Transcribe audio to text using LiquidAI model."""
    sample_rate, audio_data = audio_tuple

    print(f"[STT] Received audio: sr={sample_rate}, shape={audio_data.shape}")

    # Handle different input formats
    if audio_data.dtype == np.int16:
        audio_float = audio_data.astype(np.float32) / 32768.0
    elif audio_data.dtype == np.float32:
        audio_float = audio_data
    else:
        audio_float = audio_data.astype(np.float32)

    # Resample if needed
    if sample_rate != SAMPLE_RATE:
        audio_float = librosa.resample(
            audio_float.flatten(),
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE
        )
        sample_rate = SAMPLE_RATE

    # Ensure 1D then make 2D for model
    if len(audio_float.shape) > 1:
        audio_float = audio_float.flatten()

    # Convert to tensor [1, samples]
    audio_tensor = torch.from_numpy(audio_float).unsqueeze(0).to(device)

    # Create chat state for ASR
    chat = ChatState(processor)
    chat.new_turn("system")
    chat.add_text("Perform ASR.")
    chat.end_turn()

    chat.new_turn("user")
    chat.add_audio(audio_tensor, sampling_rate=sample_rate)
    chat.end_turn()

    chat.new_turn("assistant")

    # Generate transcription
    outputs = []
    with torch.no_grad():
        for token in model.generate_sequential(**chat, max_new_tokens=256):
            outputs.append(token)

    # Decode text tokens only
    text_parts = []
    for token in outputs:
        if token.numel() == 1:
            try:
                decoded = processor.text.decode(token)
                if decoded.strip():
                    text_parts.append(decoded)
            except:
                pass

    result = "".join(text_parts).strip()
    # Remove special tokens
    for token in ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]:
        result = result.replace(token, "")
    return result.strip()

# ============================================================================
# Text-to-Speech (TTS)
# ============================================================================

def synthesize_speech(text: str):
    """
    Generate speech from text and yield audio.
    Yields: tuple(sample_rate, numpy_array with shape (1, num_samples))
    """
    print(f"[TTS] Synthesizing: '{text}'")

    # Create chat state for TTS
    chat = ChatState(processor)
    chat.new_turn("system")
    chat.add_text("Perform TTS.")
    chat.end_turn()

    chat.new_turn("user")
    chat.add_text(text)
    chat.end_turn()

    chat.new_turn("assistant")

    # Collect ALL audio tokens first (batch mode - more stable)
    audio_tokens = []

    with torch.no_grad():
        for token in model.generate_sequential(**chat, max_new_tokens=512,
                                               audio_temperature=0.8, audio_top_k=64):
            if token.numel() > 1:  # Audio token (8 codebooks)
                audio_tokens.append(token)

    print(f"[TTS] Generated {len(audio_tokens)} audio tokens")

    # Decode all at once (same as batch Audio API)
    if len(audio_tokens) >= 2:
        chunk = decode_audio_batch(audio_tokens)
        if chunk is not None:
            yield chunk

    print("[TTS] Synthesis complete")

def decode_audio_batch(audio_tokens):
    """
    Decode all audio tokens at once (batch mode).
    Returns: tuple(sample_rate, numpy_array with shape (1, num_samples)) or None
    """
    if not audio_tokens or len(audio_tokens) < 2:
        print("[TTS] Not enough audio tokens to decode")
        return None

    try:
        # Stack tokens: (batch=1, num_codebooks=8, sequence_length)
        # Skip last token (often incomplete)
        mimi_codes = torch.stack(audio_tokens[:-1], 1).unsqueeze(0)
        print(f"[TTS] Mimi codes shape: {mimi_codes.shape}")

        with torch.no_grad():
            waveform = processor.mimi.decode(mimi_codes)[0]

        print(f"[TTS] Waveform shape: {waveform.shape}")

        # Convert to numpy with shape (1, num_samples)
        audio_np = waveform.cpu().numpy()
        if len(audio_np.shape) == 1:
            audio_np = audio_np.reshape(1, -1)

        return (OUTPUT_SAMPLE_RATE, audio_np)

    except Exception as e:
        print(f"[TTS ERROR] Decode failed: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# Conversation Handler
# ============================================================================

def conversation_handler(audio):
    """
    Full conversation handler:
    1. User speaks (received via VAD)
    2. Transcribe speech to text
    3. Generate response (echo for now)
    4. Synthesize and stream audio back
    """
    if audio is None:
        yield None
        return

    print("\n" + "=" * 60)
    print("[VAD] Speech ended, processing...")

    try:
        # Step 1: Transcribe
        text = transcribe_audio(audio)
        if not text:
            print("[CONV] No speech detected")
            yield None
            return

        print(f"[CONV] User said: '{text}'")

        # Step 2: Generate response (simple echo for now)
        # TODO: Integrate with LLM for actual conversation
        response = f"You said: {text}"
        print(f"[CONV] Response: '{response}'")

        # Step 3: Synthesize and stream audio back
        for audio_chunk in synthesize_speech(response):
            yield audio_chunk

    except Exception as e:
        print(f"[ERROR] Conversation failed: {e}")
        import traceback
        traceback.print_exc()

    yield None
    print("=" * 60 + "\n")

# ============================================================================
# Create Stream and Mount on FastAPI
# ============================================================================

# Create stream with VAD
stream = Stream(
    handler=ReplyOnPause(conversation_handler),
    modality="audio",
    mode="send-receive"
)

# Mount stream on FastAPI - adds these routes:
#   /stream/webrtc/offer - WebRTC SDP exchange
#   /stream/websocket/offer - WebSocket connection
#   /stream/telephone/incoming - Twilio incoming call (TwiML)
#   /stream/telephone/handler - Twilio WebSocket handler
stream.mount(app, path="/stream")

# ============================================================================
# REST Endpoints
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """Landing page with links to all access methods"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Audio Streaming API</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
            h1 { color: #333; }
            .section { margin: 20px 0; padding: 15px; background: #f5f5f5; border-radius: 8px; }
            .endpoint { font-family: monospace; background: #e0e0e0; padding: 3px 8px; border-radius: 4px; }
            a { color: #0066cc; }
            code { background: #e0e0e0; padding: 2px 6px; border-radius: 3px; }
        </style>
    </head>
    <body>
        <h1>Audio Streaming API</h1>
        <p>Real-time speech-to-speech conversation with LiquidAI LFM2-Audio-1.5B</p>

        <div class="section">
            <h2>Browser UI (Gradio)</h2>
            <p>The easiest way to test - uses WebRTC:</p>
            <p><a href="/stream/">Open Gradio UI</a></p>
        </div>

        <div class="section">
            <h2>WebRTC Endpoint</h2>
            <p>For programmatic WebRTC connections:</p>
            <p><span class="endpoint">POST /stream/webrtc/offer</span></p>
            <p>Send SDP offer, receive SDP answer.</p>
        </div>

        <div class="section">
            <h2>WebSocket Endpoint</h2>
            <p>For WebSocket audio streaming:</p>
            <p><span class="endpoint">WS /stream/websocket/offer</span></p>
            <p>Send mu-law encoded audio, receive responses.</p>
        </div>

        <div class="section">
            <h2>Phone (Twilio)</h2>
            <p>For telephone integration via Twilio:</p>
            <p><span class="endpoint">POST /stream/telephone/incoming</span> - Webhook for incoming calls</p>
            <p><span class="endpoint">WS /stream/telephone/handler</span> - Audio stream handler</p>
            <p>Configure your Twilio number's webhook to point to <code>/stream/telephone/incoming</code></p>
        </div>

        <div class="section">
            <h2>API Endpoints</h2>
            <p><span class="endpoint">GET /health</span> - <a href="/health">Health check</a></p>
            <p><span class="endpoint">GET /status</span> - <a href="/status">Detailed status</a></p>
        </div>
    </body>
    </html>
    """

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "audio-streaming-api",
        "version": "1.0.0"
    }

@app.get("/status")
async def status():
    """Detailed status with GPU info"""
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "name": torch.cuda.get_device_name(GPU_DEVICE),
            "vram_total_gb": torch.cuda.get_device_properties(GPU_DEVICE).total_memory / 1024**3,
            "vram_used_gb": torch.cuda.memory_allocated(GPU_DEVICE) / 1024**3,
            "vram_cached_gb": torch.cuda.memory_reserved(GPU_DEVICE) / 1024**3,
        }

    return {
        "status": "healthy",
        "service": "audio-streaming-api",
        "version": "1.0.0",
        "model": MODEL_NAME,
        "model_loaded": model is not None,
        "gpu": gpu_info,
        "endpoints": {
            "ui": "/stream/",
            "webrtc": "POST /stream/webrtc/offer",
            "websocket": "WS /stream/websocket/offer",
            "phone_incoming": "POST /stream/telephone/incoming",
            "phone_handler": "WS /stream/telephone/handler"
        },
        "ports": {
            "streaming_api": API_PORT,
            "batch_api": 5006,
            "adapter": 5007
        }
    }

# ============================================================================
# Startup Event
# ============================================================================

@app.on_event("startup")
async def startup():
    """Load model on startup"""
    print("=" * 60)
    print("Starting Audio Streaming API...")
    print("=" * 60)
    load_model()
    print("\n" + "=" * 60)
    print("Audio Streaming API Ready!")
    print("=" * 60)
    print(f"Browser UI:  http://localhost:{API_PORT}/stream/")
    print(f"WebRTC:      POST http://localhost:{API_PORT}/stream/webrtc/offer")
    print(f"WebSocket:   ws://localhost:{API_PORT}/stream/websocket/offer")
    print(f"Phone:       Configure Twilio webhook to http://YOUR_PUBLIC_URL/stream/telephone/incoming")
    print("=" * 60)

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)
