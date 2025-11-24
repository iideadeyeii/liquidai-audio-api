#!/bin/bash
#
# Start Dictation Web UI
# Launches the Gradio-based web interface for audio dictation
#

echo "🎤 Starting Audio Dictation Web UI..."
echo ""

# Activate conda environment
source ~/miniconda3/bin/activate
conda activate liquid-audio

# Check if Audio API is running
if ! curl -s http://localhost:5006/health > /dev/null 2>&1; then
    echo "⚠️  Warning: Audio API doesn't appear to be running"
    echo "   Start it with: sudo systemctl start audio-api"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Exiting..."
        exit 1
    fi
fi

# Change to app directory
cd ~/Projects/audio-api/dictation-app

# Run the web UI
python dictation_webui.py
