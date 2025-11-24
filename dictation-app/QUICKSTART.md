# Audio Dictation App - Quick Start

**🎤 Real-time voice dictation with clipboard integration**

---

## Choose Your Interface

### 🌐 Web UI (Recommended)

```bash
cd ~/Projects/audio-api/dictation-app
./start_webui.sh
```
**Access at**: http://localhost:7870
- Click button to record/stop
- View transcription in browser
- See history of recent transcriptions

### ⌨️ CLI Version

```bash
cd ~/Projects/audio-api/dictation-app
./start_dictation.sh
```
- Press SPACE to record/stop
- Auto-copies to clipboard
- Terminal-based interface

---

## What It Does

1. **Press SPACE** → Start recording
2. **Speak** → Say what you want to transcribe
3. **Press SPACE** → Stop recording
4. **Wait 1-2 seconds** → Transcription completes
5. **Press Ctrl+V** → Paste transcription anywhere!

---

## Storage

All transcriptions saved to `~/dictation_logs/`:
- **Audio files**: `~/dictation_logs/audio/*.wav`
- **Transcriptions log**: `~/dictation_logs/transcriptions.jsonl`

---

## View Recent Transcriptions

```bash
# Last 5 transcriptions
tail -5 ~/dictation_logs/transcriptions.jsonl | jq -r '.transcription'

# Search for a word
grep -i "keyword" ~/dictation_logs/transcriptions.jsonl | jq .transcription
```

---

## Manual Start (without launcher)

```bash
conda activate liquid-audio
cd ~/Projects/audio-api/dictation-app
python dictation.py
```

---

## Troubleshooting

### Audio API not running
```bash
sudo systemctl start audio-api
systemctl status audio-api
```

### Check microphone
```bash
# Should show "TONOR G11 USB microphone" in list
python -c "import sounddevice; print(sounddevice.query_devices())"
```

### Permissions issue
```bash
sudo usermod -aG audio $USER
# Then logout and login
```

---

## Performance

- **Recording**: Real-time, no lag
- **Transcription**: ~1 second for most clips (12.9x realtime)
- **Clipboard**: Instant copy
- **Total latency**: 1-2 seconds from stop to clipboard

---

**Location**: `~/Projects/audio-api/dictation-app/`
**Full docs**: See `README.md`
