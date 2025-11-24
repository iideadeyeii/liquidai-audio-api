#!/usr/bin/env python3
"""
Test script for Speech API STT endpoint
"""
import requests
from pathlib import Path

API_URL = "http://localhost:5006"

def test_health():
    print("=" * 60)
    print("Test 1: Health Check")
    print("=" * 60)
    response = requests.get(f"{API_URL}/health")
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"API Status: {data['status']}")
        print(f"STT Loaded: {data['models_loaded']['stt']}")
        return True
    return False

def test_root():
    print("\n" + "=" * 60)
    print("Test 2: Service Info")
    print("=" * 60)
    response = requests.get(f"{API_URL}/")
    if response.status_code == 200:
        data = response.json()
        print(f"Service: {data['service']} v{data['version']}")
        return True
    return False

def test_stt():
    print("\n" + "=" * 60)
    print("Test 3: STT with Test Audio")
    print("=" * 60)
    test_file = Path("tests/test_audio.wav")  # Use your own test file
    print(f"Using audio file: {test_file}")
    with open(test_file, 'rb') as f:
        files = {'file': (test_file.name, f, 'audio/mp3')}
        data = {'mode': 'command'}
        response = requests.post(f"{API_URL}/stt", files=files, data=data)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Text: '{result['text']}'")
        print(f"Latency: {result['latency_ms']}ms")
        return True
    else:
        print(f"Error: {response.text}")
    return False

def main():
    print("Speech API - Test Suite\n")
    results = []
    for test in [test_health, test_root, test_stt]:
        try:
            results.append(test())
        except Exception as e:
            print(f"Exception: {e}")
            results.append(False)

    print("\n" + "=" * 60)
    print(f"Results: {sum(results)}/{len(results)} passed")
    print("=" * 60)

if __name__ == "__main__":
    main()
