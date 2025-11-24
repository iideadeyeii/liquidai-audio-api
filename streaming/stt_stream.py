#!/usr/bin/env python3
"""
FastRTC STT Streaming - Real-time transcription with LiquidAI
Port: 5008

Uses the same model as the main Audio API (LFM2-Audio-1.5B)
Transcriptions print to console - simple test version
"""

import sys
import numpy as np
import torch
import librosa

from fastrtc import Stream, ReplyOnPause

from liquid_audio import LFM2AudioModel, LFM2AudioProcessor, ChatState

# ============================================================================
# Configuration
# ============================================================================

MODEL_NAME = "LiquidAI/LFM2-Audio-1.5B"
SAMPLE_RATE = 16000
GPU_DEVICE = 0

# Global model (loaded once at startup)
model = None
processor = None
device = None

# ============================================================================
# Model Loading
# ============================================================================

def load_model():
    """Load LiquidAI model (called once at startup)"""
    global model, processor, device

    if model is not None:
        return  # Already loaded

    print("=" * 60)
    print("Loading LiquidAI model for STT streaming...")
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
# Transcription Function
# ============================================================================

def transcribe_audio(audio_tuple) -> str:
    """
    Transcribe audio using LiquidAI model.
    Uses the same pattern as the main Audio API.
    """
    load_model()

    sample_rate, audio_data = audio_tuple

    print(f"[DEBUG] Received audio: sr={sample_rate}, shape={audio_data.shape}, dtype={audio_data.dtype}")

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
            audio_float,
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE
        )
        sample_rate = SAMPLE_RATE

    # Ensure 1D array
    if len(audio_float.shape) > 1:
        audio_float = audio_float.flatten()

    # Convert to tensor [1, samples] - LiquidAI requires 2D
    audio_tensor = torch.from_numpy(audio_float).unsqueeze(0).to(device)
    print(f"[DEBUG] Audio tensor shape: {audio_tensor.shape}")

    # Create chat state using the official ASR pattern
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

    # Decode text tokens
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
    # Remove special tokens that may appear at end
    for token in ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]:
        result = result.replace(token, "")
    return result.strip()

# ============================================================================
# Streaming Handler (Simple - console output)
# ============================================================================

def stt_handler(audio):
    """
    ReplyOnPause handler - transcribes when user stops speaking.
    Prints transcription to console.
    Must be a generator (use yield).
    """
    if audio is None:
        yield None
        return

    print("[VAD] Speech ended, transcribing...")

    try:
        text = transcribe_audio(audio)
        if text:
            print(f"\n{'='*60}")
            print(f"TRANSCRIPTION: {text}")
            print(f"{'='*60}\n")
        else:
            print("[STT] No text detected")
    except Exception as e:
        print(f"[ERROR] Transcription failed: {e}")
        import traceback
        traceback.print_exc()

    yield None  # Must yield (generator pattern for ReplyOnPause)

# ============================================================================
# Main
# ============================================================================

# Pre-load model
print("Pre-loading model...")
load_model()

# Create stream with VAD
stream = Stream(
    handler=ReplyOnPause(stt_handler),
    modality="audio",
    mode="send-receive"  # Need bidirectional for VAD to work
)

if __name__ == "__main__":
    print("=" * 60)
    print("FastRTC STT Streaming")
    print("=" * 60)
    print("Access at: http://localhost:5008")
    print("Or from network: http://<your-ip>:5008")
    print("-" * 60)
    print("1. Click 'Record' to start")
    print("2. Speak - transcriptions appear in THIS CONSOLE when you pause")
    print("3. Click 'Stop' when done")
    print("-" * 60)
    print("Press Ctrl+C to stop server")
    print("=" * 60)

    stream.ui.launch(server_port=5008, server_name="0.0.0.0", share=False)
