# Audio Dictation App

**Real-time speech-to-text dictation using the Audio API**

Records audio from your microphone, transcribes it via the Audio API, logs all transcriptions, and automatically copies them to your clipboard.

---

## Interfaces

### 🌐 Web UI (NEW!)
- **Browser-based** - Access from any device on your network
- **One-click recording** - Toggle button to start/stop
- **Visual feedback** - Status indicators and messages
- **History view** - See recent transcriptions
- **Editable output** - Modify text before copying
- **Port**: 7870

### ⌨️ CLI Version
- **Keyboard control** - SPACE to record, Q to quit
- **Auto clipboard** - Instant copy to clipboard
- **Terminal-based** - No browser needed
- **Lightweight** - Minimal resource usage

## Features

- 🎤 **Multiple interfaces** - Web UI or CLI
- 🎙️ **Fast transcription** - Uses Audio API (12.9x realtime)
- 📋 **Clipboard integration** - Auto or manual copy
- 📝 **Comprehensive logging** - JSONL logs with timestamps
- 💾 **Audio archive** - Saves all recordings to disk
- ⚡ **Network accessible** - Use from any device (Web UI)

---

## Quick Start

### 1. Install Dependencies

```bash
# Activate the liquid-audio conda environment
conda activate liquid-audio

# Install required packages
pip install -r requirements.txt
```

### 2. Ensure Audio API is Running

```bash
# Check if Audio API is running
systemctl status audio-api

# Or start it if needed
sudo systemctl start audio-api

# Verify it's reachable
curl http://localhost:5006/health
```

### 3. Choose Your Interface

**Web UI (Recommended)**:
```bash
./start_webui.sh
# Access at http://localhost:7870
```

**CLI Version**:
```bash
./start_dictation.sh
# Press SPACE to record, Q to quit
```

---

## Usage

### Controls

| Key | Action |
|-----|--------|
| **SPACE** | Start/Stop recording |
| **q** | Quit application |

### Workflow

1. **Start recording**: Press `SPACE`
2. **Speak**: Say what you want to transcribe
3. **Stop recording**: Press `SPACE` again
4. **Wait**: Audio is transcribed (typically < 1 second)
5. **Result**: Transcription appears in terminal AND clipboard
6. **Repeat**: Press `SPACE` to record again

---

## Storage Structure

All data is saved to `~/dictation_logs/`:

```
~/dictation_logs/
├── audio/                      # WAV recordings
│   ├── 20251124_123045.wav
│   ├── 20251124_123120.wav
│   └── ...
└── transcriptions.jsonl        # Log file (one entry per line)
```

### Log Format (JSONL)

Each transcription is logged as a JSON object:

```json
{
  "id": "20251124_123045",
  "timestamp": "2025-11-24T12:30:45.123456",
  "audio_file": "~/dictation_logs/audio/20251124_123045.wav",
  "duration": 5.2,
  "transcription": "This is the transcribed text.",
  "inference_time": 0.42,
  "tokens_generated": 128
}
```

---

## Example Session

```
============================================================
🎤 Audio Dictation App
============================================================
API: http://localhost:5006/transcribe
Storage: ~/dictation_logs
Log file: ~/dictation_logs/transcriptions.jsonl
============================================================

Controls:
  SPACE - Start/Stop recording
  q     - Quit

▶️  Ready. Press SPACE to start recording...
✅ Audio API is reachable

🔴 RECORDING... (Press SPACE to stop)
⏹️  Stopped. Duration: 5.2s
🔄 Processing...
💾 Audio saved: 20251124_123045.wav
🎙️  Transcribing...

✨ Transcription (0.42s):
------------------------------------------------------------
This is a test of the dictation app. It works great!
------------------------------------------------------------
📋 Copied to clipboard!
📝 Logged to: ~/dictation_logs/transcriptions.jsonl

▶️  Ready for next recording (Press SPACE)
```

---

## Configuration

Edit the top of `dictation.py` to customize:

```python
API_URL = "http://localhost:5006/transcribe"  # Audio API endpoint
SAMPLE_RATE = 16000  # Audio quality (16kHz standard for speech)
CHANNELS = 1  # Mono audio
STORAGE_DIR = Path.home() / "dictation_logs"  # Storage location
```

---

## Troubleshooting

### "Cannot reach Audio API"

**Solution**: Make sure the Audio API service is running:

```bash
sudo systemctl start audio-api
systemctl status audio-api
```

### No audio input detected

**Solution**: Check your microphone:

```bash
# List available audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"

# Test microphone
arecord -l
```

### Clipboard not working (headless systems)

**Issue**: Clipboard requires X11/Wayland display

**Solution**: If running headless, the app will still work but clipboard copy will fail (transcription and logging will work fine)

### Permission denied on audio device

**Solution**: Add your user to the audio group:

```bash
sudo usermod -aG audio $USER
# Then log out and log back in
```

---

## Dependencies

- **requests** - HTTP client for API calls
- **pyperclip** - Clipboard integration
- **sounddevice** - Audio recording (PortAudio wrapper)
- **numpy** - Audio data handling
- **pynput** - Keyboard event handling

---

## Performance

- **Recording**: Real-time capture at 16kHz mono
- **Transcription**: 12.9x realtime (typically < 1 second for short clips)
- **Total latency**: ~1-2 seconds from stop to clipboard
- **Storage**: ~960 KB per minute of audio (16-bit WAV)

---

## Tips

1. **Short clips work best**: The API is optimized for speech, not long recordings
2. **Speak clearly**: Better audio = better transcription
3. **Use a good mic**: The TONOR G11 USB works great
4. **Check logs**: `tail -f ~/dictation_logs/transcriptions.jsonl`
5. **Archive old audio**: Move old WAV files to save space

---

## Integration Ideas

### Paste into applications

Since transcriptions are automatically copied to clipboard, you can immediately paste (`Ctrl+V`) into:
- Text editors
- Email clients
- Chat applications
- Terminal (if clipboard-enabled)

### Search transcriptions

```bash
# Search all transcriptions for a keyword
grep -i "keyword" ~/dictation_logs/transcriptions.jsonl | jq .transcription
```

### Export to text file

```bash
# Extract all transcriptions to a text file
jq -r .transcription ~/dictation_logs/transcriptions.jsonl > all_transcriptions.txt
```

### Build a voice command system

Extend the app to trigger actions based on transcribed text:

```python
if "open browser" in transcription.lower():
    os.system("firefox &")
```

---

## System Requirements

- **OS**: Linux (tested on Ubuntu 24.04)
- **Audio API**: Must be running on localhost:5006
- **Microphone**: Any USB or built-in microphone
- **Python**: 3.10+ (liquid-audio conda environment)
- **Display**: Optional (X11/Wayland for clipboard)

---

## Project Structure

```
dictation-app/
├── dictation.py          # Main application
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

---

## Related Documentation

- **Audio API**: See main project README.md

---

**Version**: 1.0.0
**Created**: 2025-11-24
**Status**: Production ready
