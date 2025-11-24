#!/usr/bin/env python3
"""Quick test of Whisper STT and Coqui TTS models on GPU 1"""

import os
import torch

# Set GPU 1
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

print("=" * 60)
print("Testing Speech Models on GPU 1")
print("=" * 60)
print()

# Test GPU
print(f"🎮 CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")  # Shows GPU 1 since CUDA_VISIBLE_DEVICES=1
print()

# Test Whisper STT
print("=" * 60)
print("Test 1: Whisper STT Model")
print("=" * 60)
try:
    from faster_whisper import WhisperModel

    print("⬇️  Loading Whisper large-v3...")
    model = WhisperModel(
        "large-v3",
        device="cuda",
        compute_type="float16",
        download_root=os.getenv("MODEL_BASE", "./models/cache") + "/whisper"
    )
    print("✅ Whisper model loaded successfully on GPU 1!")
    del model
    print()
except Exception as e:
    print(f"❌ Whisper test failed: {e}")
    import traceback
    traceback.print_exc()
    print()

# Test Coqui TTS
print("=" * 60)
print("Test 2: Coqui XTTS v2 Model")
print("=" * 60)
try:
    os.environ["COQUI_TOS_AGREED"] = "1"
    from TTS.api import TTS

    print("⬇️  Loading XTTS v2...")
    tts = TTS(
        model_name="tts_models/multilingual/multi-dataset/xtts_v2",
        progress_bar=False,
        gpu=True
    )
    print("✅ TTS model loaded successfully on GPU 1!")

    # Quick test
    print("🧪 Testing TTS with sample text...")
    tts.tts_to_file(
        text="Testing speech synthesis.",
        file_path="/tmp/test_tts.wav",
        language="en"
    )
    print("✅ TTS generation successful!")

    del tts
    print()
except Exception as e:
    print(f"❌ TTS test failed: {e}")
    import traceback
    traceback.print_exc()
    print()

print("=" * 60)
print("✅ Model Testing Complete!")
print("=" * 60)
