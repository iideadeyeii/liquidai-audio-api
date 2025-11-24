#!/usr/bin/env python3
"""
Test script for LiquidAI Audio API
Tests all endpoints: transcribe, synthesize, converse
"""

import requests
import time
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path

API_BASE = "http://localhost:5006"

print("="*60)
print("LiquidAI Audio API Test Suite")
print("="*60)

# Create test audio
print("\n[1/5] Creating test audio...")
sample_rate = 16000
duration = 3
t = np.linspace(0, duration, int(sample_rate * duration))

# Generate speech-like audio
audio = 0.3 * np.sin(2 * np.pi * 150 * t)
audio += 0.15 * np.sin(2 * np.pi * 300 * t)
audio += 0.1 * np.sin(2 * np.pi * 450 * t)
audio += 0.05 * np.random.randn(len(t))

# Envelope
envelope = np.ones_like(t)
fade_samples = int(0.1 * sample_rate)
envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
audio = audio * envelope

test_audio_path = Path("test_speech.wav")
sf.write(test_audio_path, audio, sample_rate)
print(f"✅ Created {test_audio_path} ({duration}s)")

# Test 1: Health Check
print("\n[2/5] Testing health endpoint...")
try:
    response = requests.get(f"{API_BASE}/health")
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Health check passed")
        print(f"   GPU: {data['gpu']['name']}")
        print(f"   VRAM: {data['gpu']['memory_allocated_gb']:.2f} GB allocated")
        print(f"   Storage: {data['storage']['path']}")
    else:
        print(f"❌ Health check failed: {response.status_code}")
except Exception as e:
    print(f"❌ Health check error: {e}")

# Test 2: Root endpoint
print("\n[3/5] Testing root endpoint...")
try:
    response = requests.get(f"{API_BASE}/")
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Root endpoint")
        print(f"   Service: {data['service']}")
        print(f"   Model: {data['model']}")
        print(f"   Capabilities: {len(data['capabilities'])}")
    else:
        print(f"❌ Root failed: {response.status_code}")
except Exception as e:
    print(f"❌ Root error: {e}")

# Test 3: Transcription (STT)
print("\n[4/5] Testing transcription endpoint...")
try:
    with open(test_audio_path, 'rb') as f:
        files = {'audio': ('test_speech.wav', f, 'audio/wav')}
        data = {
            'text_prompt': 'Transcribe the audio.',
            'max_tokens': 128
        }

        start = time.time()
        response = requests.post(f"{API_BASE}/transcribe", files=files, data=data)
        elapsed = time.time() - start

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Transcription successful")
            print(f"   ID: {result['id']}")
            print(f"   Text: {result['text'][:100]}..." if len(result['text']) > 100 else f"   Text: {result['text']}")
            print(f"   Audio duration: {result['audio_duration']:.2f}s")
            print(f"   Inference time: {result['inference_time']:.2f}s")
            print(f"   Tokens: {result['tokens_generated']}")
            print(f"   Total time: {elapsed:.2f}s")
        else:
            print(f"❌ Transcription failed: {response.status_code}")
            print(f"   Error: {response.text}")
except Exception as e:
    print(f"❌ Transcription error: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Synthesis (TTS)
print("\n[5/5] Testing synthesis endpoint...")
try:
    data = {
        'text': 'Hello, this is a test of the text to speech system.',
        'max_tokens': 256
    }

    start = time.time()
    response = requests.post(f"{API_BASE}/synthesize", data=data)
    elapsed = time.time() - start

    if response.status_code == 200:
        result = response.json()
        print(f"✅ Synthesis successful")
        print(f"   ID: {result['id']}")
        print(f"   Audio path: {result['audio_path']}")
        print(f"   Inference time: {result['inference_time']:.2f}s")
        print(f"   Tokens: {result['tokens_generated']}")
        print(f"   Total time: {elapsed:.2f}s")
    else:
        print(f"❌ Synthesis failed: {response.status_code}")
        print(f"   Error: {response.text}")
except Exception as e:
    print(f"❌ Synthesis error: {e}")

# Test 5: Conversation (Speech-to-Speech)
print("\n[BONUS] Testing conversation endpoint...")
try:
    with open(test_audio_path, 'rb') as f:
        files = {'audio': ('test_speech.wav', f, 'audio/wav')}
        data = {
            'system_prompt': 'Respond briefly.',
            'max_tokens': 64
        }

        start = time.time()
        response = requests.post(f"{API_BASE}/converse", files=files, data=data)
        elapsed = time.time() - start

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Conversation successful")
            print(f"   ID: {result['id']}")
            print(f"   Text response: {result.get('text_response', 'N/A')}")
            print(f"   Audio response: {result.get('audio_response_path', 'N/A')}")
            print(f"   Inference time: {result['inference_time']:.2f}s")
            print(f"   Tokens: {result['tokens_generated']}")
            print(f"   Total time: {elapsed:.2f}s")
        else:
            print(f"❌ Conversation failed: {response.status_code}")
            print(f"   Error: {response.text}")
except Exception as e:
    print(f"❌ Conversation error: {e}")

# Cleanup
test_audio_path.unlink()

print("\n" + "="*60)
print("TEST SUITE COMPLETE")
print("="*60)
print("\n📝 Check logs at: $STORAGE_BASE/YYYY-MM-DD/")
print("   - transcriptions.jsonl")
print("   - synthesis.jsonl")
print("   - conversations.jsonl")
print("="*60)
