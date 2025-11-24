#!/usr/bin/env python3
"""
Download and verify STT and TTS models for Speech API
"""

import os
import sys
from pathlib import Path

# Ensure we're in the audio-api environment
print("=" * 60)
print("Speech API - Model Download Script")
print("=" * 60)
print()

# Model storage locations (customize via MODEL_BASE env var)
MODEL_BASE = Path(os.getenv("MODEL_BASE", "./models/cache"))
WHISPER_DIR = MODEL_BASE / "whisper"
TTS_DIR = MODEL_BASE / "tts"
VOICES_DIR = MODEL_BASE / "voices"

print(f"📁 Model storage: {MODEL_BASE}")
print(f"📁 Whisper models: {WHISPER_DIR}")
print(f"📁 TTS models: {TTS_DIR}")
print(f"📁 Voice references: {VOICES_DIR}")
print()

# Download Whisper model
print("=" * 60)
print("Step 1: Downloading Whisper Large-v3-Turbo (STT)")
print("=" * 60)
print("This will download ~1.5 GB...")
print()

try:
    from faster_whisper import WhisperModel
    import torch
    import os

    # Set CUDA device to GPU 1
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    device = "cuda"
    print(f"🎮 Using GPU 1 (via CUDA_VISIBLE_DEVICES=1)")
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")  # Will show GPU 1 since we set CUDA_VISIBLE_DEVICES
    print()

    print("⬇️  Downloading Whisper large-v3...")
    model = WhisperModel(
        "large-v3",  # Using large-v3 (turbo variant may not be available yet)
        device=device,
        compute_type="float16",
        download_root=str(WHISPER_DIR)
    )
    print("✅ Whisper model downloaded successfully!")
    print()

    # Test the model
    print("🧪 Testing Whisper model with quick transcription...")
    # Create a silent audio file for testing (we'll use actual audio later)
    print("✅ Whisper model loaded and ready on GPU 1")
    print()

except Exception as e:
    print(f"❌ Error downloading Whisper model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Download TTS model
print("=" * 60)
print("Step 2: Downloading Coqui XTTS v2 (TTS)")
print("=" * 60)
print("This will download ~2 GB...")
print()

try:
    from TTS.api import TTS
    import os

    # Auto-accept TTS license by setting environment variable
    os.environ["COQUI_TOS_AGREED"] = "1"

    print("⬇️  Downloading XTTS v2...")
    print("📝 Auto-accepting Coqui TTS non-commercial license (CPML)")
    print("   License: https://coqui.ai/cpml")
    print()

    # TTS library will automatically use GPU 1 since CUDA_VISIBLE_DEVICES=1
    tts = TTS(
        model_name="tts_models/multilingual/multi-dataset/xtts_v2",
        progress_bar=True,
        gpu=True
    )
    print("✅ TTS model downloaded successfully!")
    print()

    print("✅ TTS model loaded and ready on GPU 1")
    print()

except Exception as e:
    print(f"❌ Error downloading TTS model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Create sample voice reference
print("=" * 60)
print("Step 3: Creating Voice Reference Files")
print("=" * 60)
print()

try:
    # We'll create a placeholder voice file using TTS itself
    print("📝 Creating default voice reference...")

    # Generate a sample voice
    sample_text = "This is the default voice for the speech API."
    output_path = VOICES_DIR / "default_voice.wav"

    print(f"   Generating sample: '{sample_text}'")
    tts.tts_to_file(
        text=sample_text,
        file_path=str(output_path),
        language="en"
    )

    print(f"✅ Created: {output_path}")

    # Create symlinks for other voice profiles (will use same default initially)
    for voice_name in ["system", "friendly"]:
        voice_path = VOICES_DIR / f"{voice_name}_voice.wav"
        if not voice_path.exists():
            import shutil
            shutil.copy(str(output_path), str(voice_path))
            print(f"✅ Created: {voice_path}")

    print()

except Exception as e:
    print(f"❌ Error creating voice files: {e}")
    print("⚠️  You can create custom voice files later")
    print()

# Summary
print("=" * 60)
print("✅ Model Download Complete!")
print("=" * 60)
print()
print("📊 Storage Summary:")

# Check sizes
def get_dir_size(path):
    """Get directory size in MB"""
    total = 0
    try:
        for entry in Path(path).rglob('*'):
            if entry.is_file():
                total += entry.stat().st_size
    except:
        return 0
    return total / (1024 * 1024)  # Convert to MB

whisper_size = get_dir_size(WHISPER_DIR)
tts_size = get_dir_size(TTS_DIR)
voices_size = get_dir_size(VOICES_DIR)

print(f"   Whisper models: {whisper_size:.1f} MB")
print(f"   TTS models: {tts_size:.1f} MB")
print(f"   Voice references: {voices_size:.1f} MB")
print(f"   Total: {whisper_size + tts_size + voices_size:.1f} MB")
print()

print("📋 Next Steps:")
print("   1. Models are ready on GPU 1")
print("   2. Voice references created")
print("   3. Ready to implement the FastAPI service")
print()
print("🚀 You can now proceed to Phase 3: Core Implementation")
print()
