# Audio Dictation Web UI Guide

**Gradio-based web interface for voice dictation**

---

## Quick Start

```bash
cd ~/Projects/audio-api/dictation-app
./start_webui.sh
```

**Access at**: http://localhost:7870 (or http://<your-ip>:7870 from other devices)

---

## Features

### 🎙️ Recording Control
- **One-click toggle**: Single button to start/stop recording
- **Visual status**: Real-time status indicator and messages
- **Duration tracking**: See how long you've been recording

### 📝 Transcription Display
- **Latest transcription**: Large text box with transcribed text
- **Copy button**: Built-in copy to clipboard
- **Editable**: Make corrections before saving elsewhere

### 📜 History View
- **Recent 10 transcriptions**: Scrollable history panel
- **Timestamps**: When each transcription was made
- **Performance stats**: Audio duration and inference time
- **Refresh button**: Update history on demand

### ⚙️ Settings Panel
- **API Status**: Live connection check
- **Storage Location**: Where files are saved
- **Easy reference**: All info in one place

---

## How to Use

### Basic Workflow

1. **Open** http://localhost:7870 in your browser
2. **Click** "🎙️ Start Recording"
3. **Speak** your message
4. **Click** "⏹️ Stop Recording"
5. **Wait** 1-2 seconds for transcription
6. **Read** transcription in the text box
7. **Copy** using the copy button if needed
8. **Repeat** as needed!

### Advanced Usage

**View History**:
- Click "🔄 Refresh History" to see recent transcriptions
- Each entry shows timestamp, duration, and full text

**Edit Transcriptions**:
- The transcription text box is editable
- Make corrections before copying

**Multi-Device Access**:
- Access from any device on your network
- URL: http://<your-ip>:7870

---

## Interface Layout

```
┌─────────────────────────────────────────────────────────┐
│                 🎤 Audio Dictation                      │
├─────────────────────────────────────┬───────────────────┤
│ Recording                           │ Settings          │
│                                     │                   │
│ [🎙️ Start Recording] [Status: Ready]│ API Status:      │
│                                     │ ✅ Reachable      │
│ Message: Ready to record            │                   │
│                                     │ Storage:          │
│ Latest Transcription                │ ~/dictation_logs  │
│ ┌─────────────────────────────────┐ │                   │
│ │ Transcribed text appears here   │ │ Recent History    │
│ │ (editable, with copy button)    │ │                   │
│ │                                 │ │ [🔄 Refresh]      │
│ │                                 │ │                   │
│ │                                 │ │ ┌───────────────┐ │
│ └─────────────────────────────────┘ │ │ History items │ │
│                                     │ │ with timestamps│ │
│                                     │ └───────────────┘ │
└─────────────────────────────────────┴───────────────────┘
```

---

## Recording States

### Ready State
- **Button**: "🎙️ Start Recording" (blue)
- **Status**: "Ready"
- **Message**: "Ready to record"
- **Action**: Click to start recording

### Recording State
- **Button**: "⏹️ Stop Recording" (blue)
- **Status**: "🎙️ Listening"
- **Message**: "🔴 Recording... Click again to stop"
- **Action**: Click to stop and transcribe

### Processing State
- **Button**: "🎙️ Start Recording" (grayed)
- **Status**: "Processing..."
- **Message**: "⏹️ Stopped. Processing X.Xs of audio..."
- **Action**: Wait for transcription

### Complete State
- **Button**: "🎙️ Start Recording" (blue)
- **Status**: "Ready"
- **Message**: "✅ Transcribed in X.XXs"
- **Action**: Ready for next recording

---

## Status Messages

| Icon | Message | Meaning |
|------|---------|---------|
| ✅ | Audio API is reachable | Backend is ready |
| ⚠️ | Audio API returned non-200 status | Backend issue |
| ❌ | Cannot reach Audio API | Backend offline |
| 🔴 | Recording... | Currently capturing audio |
| ⏹️ | Stopped | Recording finished |
| 🔄 | Processing | Transcribing audio |
| ✅ | Transcribed in X.XXs | Success! |

---

## Configuration

### Port
Default: **7870**

To change, edit `dictation_webui.py`:
```python
app.launch(
    server_port=7870,  # Change this number
    ...
)
```

### Network Access
- **Local only**: `server_name="127.0.0.1"`
- **LAN access**: `server_name="0.0.0.0"` (current default)
- **Public share**: Add `share=True` (uses Gradio tunneling)

### History Count
Default: **10 recent transcriptions**

To change, edit in `refresh_history()`:
```python
transcriptions = load_recent_transcriptions(10)  # Change this number
```

---

## Troubleshooting

### Web UI Won't Start

**Check if port is in use**:
```bash
ss -tulpn | grep 7870
```

**Try different port**:
Edit `dictation_webui.py` and change `server_port`

### "Cannot reach Audio API"

**Start the Audio API**:
```bash
sudo systemctl start audio-api
systemctl status audio-api
```

**Check API health**:
```bash
curl http://localhost:5006/health
```

### Recording Not Working

**Check microphone**:
```bash
python -c "import sounddevice; print(sounddevice.query_devices())"
```

**Permission issues**:
```bash
sudo usermod -aG audio $USER
# Then logout and login
```

### History Not Showing

**Click refresh button** - History isn't auto-refreshed

**Check log file exists**:
```bash
ls -lh ~/dictation_logs/transcriptions.jsonl
```

### Browser Can't Connect

**Firewall blocking port**:
```bash
sudo ufw status
sudo ufw allow 7870
```

**Wrong URL**:
- Local: `http://localhost:7870`
- Network: `http://<your-ip>:7870`

---

## Comparison: CLI vs Web UI

| Feature | CLI Version | Web UI Version |
|---------|------------|---------------|
| **Interface** | Terminal | Browser |
| **Controls** | SPACE key | Click button |
| **Status** | Text messages | Visual indicators |
| **Transcription** | Terminal output | Text box (editable) |
| **History** | Log file only | Visual list |
| **Copy** | Auto clipboard | Manual copy button |
| **Access** | Local only | Network accessible |
| **Requirements** | pynput | Gradio |

**Use CLI when**: Working in terminal, keyboard-only workflow
**Use Web UI when**: Prefer visual interface, accessing from other devices, want history view

---

## Advanced Features

### API Integration

The Web UI can be embedded in other applications:

```python
import gradio as gr
from dictation_webui import create_ui

app = create_ui()
app.launch()
```

### Custom Styling

Edit the Gradio theme in `dictation_webui.py`:
```python
gr.Blocks(theme=gr.themes.Soft())  # Try: Base, Glass, Monochrome
```

### Concurrent Users

The web UI supports multiple simultaneous users, each with independent recording sessions.

---

## Storage

All transcriptions (from both CLI and Web UI) are saved to:
- **Audio files**: `~/dictation_logs/audio/*.wav`
- **Log file**: `~/dictation_logs/transcriptions.jsonl`

Both interfaces share the same storage, so transcriptions from either are visible to both.

---

## Performance

- **Web UI overhead**: ~50MB RAM (Gradio server)
- **Recording latency**: Same as CLI (~0ms)
- **Transcription speed**: Same as CLI (12.9x realtime)
- **Network latency**: <50ms on LAN
- **Concurrent users**: Limited by API capacity

---

## Security Notes

- **Local network**: Web UI accessible on LAN (0.0.0.0)
- **No authentication**: Open to any network user
- **HTTPS**: Not configured (uses HTTP)
- **Production use**: Add authentication if needed

For public deployment, consider adding:
- Username/password authentication
- HTTPS via reverse proxy (nginx)
- Rate limiting
- Session management

---

## Related Files

- **Web UI**: `dictation_webui.py` (main application)
- **Launcher**: `start_webui.sh` (startup script)
- **CLI version**: `dictation.py` (keyboard control)
- **Requirements**: `requirements.txt` (includes gradio)

---

## Quick Commands

```bash
# Start web UI
./start_webui.sh

# Start in background
nohup ./start_webui.sh > /dev/null 2>&1 &

# Check if running
ss -tulpn | grep 7870

# View logs
tail -f ~/dictation_logs/transcriptions.jsonl

# Stop (Ctrl+C in terminal, or)
pkill -f dictation_webui
```

---

**Version**: 1.0.0
**Port**: 7870
**Created**: 2025-11-24
**Status**: Production Ready
