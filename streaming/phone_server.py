#!/usr/bin/env python3
"""
FastRTC Phone Server - Call the AI via real phone number
Port: 5012

Uses fastphone() to get a temporary free phone number via Gradio tunnel.
For persistent numbers, use Twilio with streaming_api.py instead.

Usage:
    python phone_server.py
    # Will print phone number and access code
    # Call the number, enter access code when prompted

Requirements:
    - HuggingFace token with API access (for tunneling)
    - Set HF_TOKEN environment variable or pass to fastphone()
"""

import sys
import os
import numpy as np
import torch
import librosa

from fastrtc import Stream, ReplyOnPause

from liquid_audio import LFM2AudioModel, LFM2AudioProcessor, ChatState

# ============================================================================
# Configuration
# ============================================================================

MODEL_NAME = "LiquidAI/LFM2-Audio-1.5B"
SAMPLE_RATE = 16000  # Input sample rate for model
OUTPUT_SAMPLE_RATE = 24000  # Mimi decoder outputs at 24kHz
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
    print("Loading LiquidAI model for phone server...")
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

    # Resample if needed (phone audio is usually 8kHz mu-law)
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
    """Generate speech from text and yield audio."""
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

    # Decode all at once
    if len(audio_tokens) >= 2:
        chunk = decode_audio_batch(audio_tokens)
        if chunk is not None:
            yield chunk

    print("[TTS] Synthesis complete")

def decode_audio_batch(audio_tokens):
    """Decode all audio tokens at once (batch mode)."""
    if not audio_tokens or len(audio_tokens) < 2:
        return None

    try:
        mimi_codes = torch.stack(audio_tokens[:-1], 1).unsqueeze(0)

        with torch.no_grad():
            waveform = processor.mimi.decode(mimi_codes)[0]

        audio_np = waveform.cpu().numpy()
        if len(audio_np.shape) == 1:
            audio_np = audio_np.reshape(1, -1)

        return (OUTPUT_SAMPLE_RATE, audio_np)

    except Exception as e:
        print(f"[TTS ERROR] Decode failed: {e}")
        return None

# ============================================================================
# Phone Conversation Handler
# ============================================================================

def phone_conversation_handler(audio):
    """
    Phone conversation handler - same as browser but optimized for phone audio.
    Phone audio is typically 8kHz mu-law, resampled by FastRTC.
    """
    if audio is None:
        yield None
        return

    print("\n" + "=" * 60)
    print("[PHONE] Speech detected, processing...")

    try:
        # Step 1: Transcribe
        text = transcribe_audio(audio)
        if not text:
            print("[PHONE] No speech detected")
            yield None
            return

        print(f"[PHONE] Caller said: '{text}'")

        # Step 2: Generate response (echo for now)
        # TODO: Integrate with LLM for actual conversation
        response = f"You said: {text}"
        print(f"[PHONE] Response: '{response}'")

        # Step 3: Synthesize and stream audio back
        for audio_chunk in synthesize_speech(response):
            yield audio_chunk

    except Exception as e:
        print(f"[ERROR] Phone conversation failed: {e}")
        import traceback
        traceback.print_exc()

    yield None
    print("=" * 60 + "\n")

# ============================================================================
# Create Stream
# ============================================================================

# Pre-load model
print("Pre-loading model...")
load_model()

# Create stream with VAD for phone
stream = Stream(
    handler=ReplyOnPause(phone_conversation_handler),
    modality="audio",
    mode="send-receive"
)

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("FastRTC Phone Server")
    print("=" * 60)
    print("Starting phone service...")
    print("")
    print("NOTE: This uses fastphone() which requires:")
    print("  1. HuggingFace token (HF_TOKEN env var)")
    print("  2. Internet connection for Gradio tunnel")
    print("")
    print("For persistent Twilio numbers, use streaming_api.py instead.")
    print("=" * 60)

    # Check for HF token
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("\nWARNING: HF_TOKEN not set!")
        print("Set it with: export HF_TOKEN=hf_xxxxx")
        print("Or get a token at: https://huggingface.co/settings/tokens")
        print("\nAttempting to start anyway (may fail)...\n")

    # Launch with fastphone() - this creates a tunnel and gets a phone number
    # The phone number and access code will be printed to console
    stream.fastphone(
        token=hf_token,
        host="0.0.0.0",
        port=5012
    )
