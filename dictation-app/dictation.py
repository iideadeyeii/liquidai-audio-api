#!/usr/bin/env python3
"""
Audio Dictation App - STT with Clipboard Integration

Records audio, transcribes via Audio API, logs to file, and copies to clipboard.

Usage:
    python dictation.py

Controls:
    SPACE - Start/Stop recording
    q - Quit
"""

import os
import sys
import time
import json
import wave
import threading
import requests
import pyperclip
import sounddevice as sd
import numpy as np
from pathlib import Path
from datetime import datetime
from pynput import keyboard

# ============================================================================
# Configuration
# ============================================================================

API_URL = "http://localhost:5006/transcribe"
SAMPLE_RATE = 16000  # 16kHz for speech
CHANNELS = 1  # Mono
DTYPE = np.int16

# Storage paths
STORAGE_DIR = Path.home() / "dictation_logs"
AUDIO_DIR = STORAGE_DIR / "audio"
LOG_FILE = STORAGE_DIR / "transcriptions.jsonl"

# Ensure directories exist
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Global State
# ============================================================================

recording = False
audio_data = []
current_recording = None

# ============================================================================
# Audio Recording
# ============================================================================

def audio_callback(indata, frames, time_info, status):
    """Callback for audio stream - collects audio data"""
    if status:
        print(f"Status: {status}", file=sys.stderr)
    if recording:
        audio_data.append(indata.copy())

def start_recording():
    """Start recording audio"""
    global recording, audio_data, current_recording

    if recording:
        return

    recording = True
    audio_data = []
    current_recording = {
        "id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "start_time": time.time()
    }

    print("\n🔴 RECORDING... (Press SPACE to stop)")

def stop_recording():
    """Stop recording and process audio"""
    global recording, current_recording

    if not recording:
        return

    recording = False
    duration = time.time() - current_recording["start_time"]

    print(f"⏹️  Stopped. Duration: {duration:.1f}s")

    if not audio_data:
        print("⚠️  No audio recorded")
        return

    # Process the recording in a separate thread
    threading.Thread(target=process_recording, daemon=True).start()

def process_recording():
    """Process recorded audio - save, transcribe, log, and copy to clipboard"""
    global audio_data, current_recording

    print("🔄 Processing...")

    try:
        # Combine audio chunks
        audio_array = np.concatenate(audio_data, axis=0)

        # Save to WAV file
        audio_file = AUDIO_DIR / f"{current_recording['id']}.wav"
        with wave.open(str(audio_file), 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_array.tobytes())

        print(f"💾 Audio saved: {audio_file.name}")

        # Transcribe via Audio API
        print("🎙️  Transcribing...")
        with open(audio_file, 'rb') as f:
            files = {'audio': (audio_file.name, f, 'audio/wav')}
            data = {'max_tokens': 512}

            response = requests.post(API_URL, files=files, data=data, timeout=30)
            response.raise_for_status()
            result = response.json()

        transcription = result.get('text', '')
        inference_time = result.get('inference_time', 0)

        if not transcription:
            print("⚠️  No transcription returned")
            return

        print(f"\n✨ Transcription ({inference_time:.2f}s):")
        print("-" * 60)
        print(transcription)
        print("-" * 60)

        # Copy to clipboard
        try:
            pyperclip.copy(transcription)
            print("📋 Copied to clipboard!")
        except Exception as e:
            print(f"⚠️  Clipboard copy failed: {e}")

        # Log to JSONL file
        log_entry = {
            "id": current_recording['id'],
            "timestamp": datetime.now().isoformat(),
            "audio_file": str(audio_file),
            "duration": result.get('audio_duration', 0),
            "transcription": transcription,
            "inference_time": inference_time,
            "tokens_generated": result.get('tokens_generated', 0)
        }

        with open(LOG_FILE, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')

        print(f"📝 Logged to: {LOG_FILE}")
        print("\n▶️  Ready for next recording (Press SPACE)")

    except requests.exceptions.RequestException as e:
        print(f"❌ API Error: {e}")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

# ============================================================================
# Keyboard Control
# ============================================================================

def on_press(key):
    """Handle key press events"""
    try:
        # Space key toggles recording
        if key == keyboard.Key.space:
            if recording:
                stop_recording()
            else:
                start_recording()

        # 'q' key quits
        elif hasattr(key, 'char') and key.char == 'q':
            print("\n👋 Exiting...")
            return False  # Stop listener

    except Exception as e:
        print(f"Key handler error: {e}")

# ============================================================================
# Main
# ============================================================================

def main():
    """Main application loop"""
    print("="*60)
    print("🎤 Audio Dictation App")
    print("="*60)
    print(f"API: {API_URL}")
    print(f"Storage: {STORAGE_DIR}")
    print(f"Log file: {LOG_FILE}")
    print("="*60)
    print("\nControls:")
    print("  SPACE - Start/Stop recording")
    print("  q     - Quit")
    print("\n▶️  Ready. Press SPACE to start recording...")

    # Check API availability
    try:
        response = requests.get("http://localhost:5006/health", timeout=5)
        if response.status_code == 200:
            print("✅ Audio API is reachable")
        else:
            print("⚠️  Audio API returned non-200 status")
    except Exception as e:
        print(f"⚠️  Cannot reach Audio API: {e}")
        print("   Make sure the API is running: systemctl status audio-api")

    # Start audio stream
    try:
        with sd.InputStream(
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            dtype=DTYPE,
            callback=audio_callback
        ):
            # Start keyboard listener
            with keyboard.Listener(on_press=on_press) as listener:
                listener.join()

    except KeyboardInterrupt:
        print("\n👋 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nGoodbye!")

if __name__ == "__main__":
    main()
