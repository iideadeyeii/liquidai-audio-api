#!/usr/bin/env python3
"""
Audio Dictation Web UI - Gradio Interface

Web-based voice dictation with mic toggle and transcription display.

Usage:
    python dictation_webui.py

Access at: http://localhost:7870
"""

import os
import time
import json
import wave
import threading
import requests
import gradio as gr
import sounddevice as sd
import numpy as np
from pathlib import Path
from datetime import datetime
from queue import Queue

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

class RecordingState:
    """Manages recording state"""
    def __init__(self):
        self.is_recording = False
        self.audio_queue = Queue()
        self.audio_data = []
        self.stream = None
        self.start_time = None
        self.recording_id = None

    def start(self):
        """Start recording"""
        if self.is_recording:
            return False

        self.is_recording = True
        self.audio_data = []
        self.start_time = time.time()
        self.recording_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Start audio stream
        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"Audio status: {status}")
            if self.is_recording:
                self.audio_queue.put(indata.copy())

        self.stream = sd.InputStream(
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            dtype=DTYPE,
            callback=audio_callback
        )
        self.stream.start()
        return True

    def stop(self):
        """Stop recording and return audio data"""
        if not self.is_recording:
            return None, 0

        self.is_recording = False

        # Stop stream
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        # Collect all audio data
        while not self.audio_queue.empty():
            self.audio_data.append(self.audio_queue.get())

        duration = time.time() - self.start_time

        if not self.audio_data:
            return None, 0

        # Combine audio chunks
        audio_array = np.concatenate(self.audio_data, axis=0)
        return audio_array, duration

    def is_active(self):
        """Check if currently recording"""
        return self.is_recording

# Global recording state
recorder = RecordingState()

# ============================================================================
# Core Functions
# ============================================================================

def save_audio_file(audio_array: np.ndarray, recording_id: str) -> Path:
    """Save audio array to WAV file"""
    audio_file = AUDIO_DIR / f"{recording_id}.wav"

    with wave.open(str(audio_file), 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_array.tobytes())

    return audio_file

def transcribe_audio(audio_file: Path) -> dict:
    """Transcribe audio via Audio API"""
    try:
        with open(audio_file, 'rb') as f:
            files = {'audio': (audio_file.name, f, 'audio/wav')}
            data = {'max_tokens': 512}

            response = requests.post(API_URL, files=files, data=data, timeout=30)
            response.raise_for_status()
            return response.json()
    except Exception as e:
        return {"error": str(e)}

def save_to_log(log_data: dict):
    """Save transcription to JSONL log"""
    with open(LOG_FILE, 'a') as f:
        f.write(json.dumps(log_data) + '\n')

def load_recent_transcriptions(count: int = 10) -> list:
    """Load recent transcriptions from log file"""
    if not LOG_FILE.exists():
        return []

    transcriptions = []
    with open(LOG_FILE, 'r') as f:
        for line in f:
            try:
                transcriptions.append(json.loads(line))
            except:
                continue

    # Return most recent first
    return transcriptions[-count:][::-1]

# ============================================================================
# Gradio Interface Functions
# ============================================================================

def toggle_recording(is_recording_state):
    """Toggle recording on/off"""
    if is_recording_state:
        # Currently recording, so stop
        audio_array, duration = recorder.stop()

        if audio_array is None:
            return (
                False,
                "⏹️ Stopped (no audio recorded)",
                "Ready to record",
                ""
            )

        # Save audio file
        audio_file = save_audio_file(audio_array, recorder.recording_id)

        # Transcribe audio (synchronous - takes 1-2 seconds)
        result = transcribe_audio(audio_file)

        if "error" in result:
            return (
                False,
                f"❌ Error: {result['error']}",
                "Error",
                ""
            )

        transcription = result.get('text', '')
        inference_time = result.get('inference_time', 0)

        # Log to file
        log_entry = {
            "id": recorder.recording_id,
            "timestamp": datetime.now().isoformat(),
            "audio_file": str(audio_file),
            "duration": duration,
            "transcription": transcription,
            "inference_time": inference_time,
            "tokens_generated": result.get('tokens_generated', 0)
        }
        save_to_log(log_entry)

        return (
            False,
            f"✅ Transcribed in {inference_time:.2f}s",
            "Ready to record",
            transcription
        )
    else:
        # Not recording, so start
        success = recorder.start()
        if success:
            return (
                True,
                "🔴 Recording... Click again to stop",
                "🎙️ Listening",
                ""
            )
        else:
            return (
                False,
                "⚠️ Failed to start recording",
                "Error",
                ""
            )

def get_recording_status():
    """Get current recording status"""
    if recorder.is_active():
        elapsed = time.time() - recorder.start_time
        return f"🔴 Recording... ({elapsed:.1f}s)", "🎙️ Listening"
    return "Ready to record", "Ready"

def refresh_history():
    """Refresh transcription history"""
    transcriptions = load_recent_transcriptions(10)

    if not transcriptions:
        return "No transcriptions yet"

    history_html = "<div style='font-family: monospace; font-size: 14px;'>"

    for t in transcriptions:
        timestamp = t.get('timestamp', 'Unknown')[:19]  # Remove microseconds
        duration = t.get('duration', 0)
        inference = t.get('inference_time', 0)
        text = t.get('transcription', '')

        history_html += f"""
        <div style='margin-bottom: 20px; padding: 10px; background: #f5f5f5; border-radius: 5px;'>
            <div style='color: #666; margin-bottom: 5px;'>
                <strong>{timestamp}</strong> | Duration: {duration:.1f}s | Inference: {inference:.2f}s
            </div>
            <div style='color: #000;'>
                {text}
            </div>
        </div>
        """

    history_html += "</div>"
    return history_html

# ============================================================================
# Gradio UI
# ============================================================================

def create_ui():
    """Create Gradio interface"""

    with gr.Blocks(title="Audio Dictation") as app:
        gr.Markdown("""
        # 🎤 Audio Dictation

        **Voice-to-text transcription with one-click recording**

        Click the button below to start/stop recording. Transcriptions are automatically saved and displayed.
        """)

        with gr.Row():
            with gr.Column(scale=2):
                # Recording controls
                gr.Markdown("### Recording")

                is_recording = gr.State(False)

                with gr.Row():
                    record_btn = gr.Button(
                        "🎙️ Start Recording",
                        variant="primary",
                        size="lg",
                        scale=2
                    )
                    status_indicator = gr.Textbox(
                        value="Ready",
                        label="Status",
                        interactive=False,
                        scale=1
                    )

                status_msg = gr.Textbox(
                    value="Ready to record",
                    label="Message",
                    interactive=False
                )

                # Transcription output
                gr.Markdown("### Latest Transcription")
                transcription_box = gr.Textbox(
                    value="",
                    label="",
                    placeholder="Transcribed text will appear here...",
                    lines=8,
                    interactive=True
                )

            with gr.Column(scale=1):
                # Configuration and history
                gr.Markdown("### Settings")

                api_status = gr.Textbox(
                    value="Checking...",
                    label="API Status",
                    interactive=False
                )

                storage_info = gr.Textbox(
                    value=f"{STORAGE_DIR}",
                    label="Storage Location",
                    interactive=False
                )

                gr.Markdown("### Recent History")

                refresh_btn = gr.Button("🔄 Refresh History", size="sm")

                history_box = gr.HTML(
                    value="<p style='color: #666;'>Click refresh to load history</p>"
                )

        # Event handlers
        def check_api_status():
            try:
                response = requests.get("http://localhost:5006/health", timeout=5)
                if response.status_code == 200:
                    return "✅ Audio API is reachable"
                else:
                    return f"⚠️ Audio API returned status {response.status_code}"
            except Exception as e:
                return f"❌ Cannot reach Audio API: {str(e)}"

        # Initialize API status on load
        app.load(check_api_status, outputs=api_status)

        # Recording toggle
        record_btn.click(
            toggle_recording,
            inputs=[is_recording],
            outputs=[is_recording, status_msg, status_indicator, transcription_box]
        ).then(
            lambda recording: "⏹️ Stop Recording" if recording else "🎙️ Start Recording",
            inputs=[is_recording],
            outputs=[record_btn]
        )

        # Refresh history
        refresh_btn.click(
            refresh_history,
            outputs=history_box
        )

        gr.Markdown("""
        ---

        **Storage**: All transcriptions are logged to `~/dictation_logs/`

        **Audio API**: Powered by LiquidAI LFM2-Audio-1.5B (12.9x realtime)

        **Quick Commands**:
        - View logs: `tail -f ~/dictation_logs/transcriptions.jsonl`
        - CLI version: `python dictation.py`
        """)

    return app

# ============================================================================
# Main
# ============================================================================

def main():
    """Launch Gradio web UI"""
    print("="*60)
    print("🎤 Audio Dictation Web UI")
    print("="*60)
    print(f"API: {API_URL}")
    print(f"Storage: {STORAGE_DIR}")
    print(f"Log file: {LOG_FILE}")
    print("="*60)

    # Check API availability
    try:
        response = requests.get("http://localhost:5006/health", timeout=5)
        if response.status_code == 200:
            print("✅ Audio API is reachable")
        else:
            print("⚠️ Audio API returned non-200 status")
    except Exception as e:
        print(f"⚠️ Cannot reach Audio API: {e}")
        print("   Make sure the API is running: systemctl status audio-api")

    print("\nLaunching web interface...")
    print("Access at: http://localhost:7870")
    print("="*60)

    app = create_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7870,
        share=False,
        show_error=True
    )

if __name__ == "__main__":
    main()
