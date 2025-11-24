#!/bin/bash
#
# Start Dictation App
# Simple launcher for the audio dictation application
#

echo "🎤 Starting Audio Dictation App..."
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

# Run the app
python dictation.py
