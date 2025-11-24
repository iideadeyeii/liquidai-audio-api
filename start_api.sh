#!/bin/bash
#
# Start LiquidAI Audio API
# Port: 5006 (default), GPU: 0 (default)
#

echo "=========================================="
echo "Starting LiquidAI Audio API"
echo "=========================================="

# Activate conda environment (adjust path as needed)
if [ -f "$HOME/miniconda3/bin/activate" ]; then
    source "$HOME/miniconda3/bin/activate"
elif [ -f "$HOME/anaconda3/bin/activate" ]; then
    source "$HOME/anaconda3/bin/activate"
fi

conda activate liquid-audio

# Set GPU (default to GPU 0)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Load .env if present
if [ -f "$(dirname "$0")/.env" ]; then
    export $(grep -v '^#' "$(dirname "$0")/.env" | xargs)
fi

# Ensure storage directory exists
STORAGE_BASE=${STORAGE_BASE:-./data}
mkdir -p "$STORAGE_BASE"

# Start API
cd "$(dirname "$0")"
python liquid_audio_api.py
