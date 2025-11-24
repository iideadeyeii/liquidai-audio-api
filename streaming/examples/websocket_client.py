#!/usr/bin/env python3
"""
WebSocket Client Example for Audio Streaming API

Demonstrates programmatic access to the streaming API via WebSocket.
Audio must be mu-law encoded.

Usage:
    python websocket_client.py

Requirements:
    pip install websockets sounddevice numpy

Note: This is a simplified example. For production use, handle
      errors, reconnection, and audio buffering more robustly.
"""

import asyncio
import base64
import json
import numpy as np
import uuid

try:
    import websockets
except ImportError:
    print("Install websockets: pip install websockets")
    exit(1)

try:
    import sounddevice as sd
except ImportError:
    print("Install sounddevice: pip install sounddevice")
    exit(1)

# Configuration - Update this URL for your server
WS_URL = "ws://localhost:5011/stream/websocket/offer"
INPUT_SAMPLE_RATE = 8000  # mu-law standard rate
OUTPUT_SAMPLE_RATE = 24000  # Model output rate
CHUNK_DURATION = 0.1  # 100ms chunks


def pcm_to_mulaw(pcm_data: np.ndarray) -> bytes:
    """Convert PCM int16 to mu-law encoded bytes."""
    # Normalize to -1, 1 range
    if pcm_data.dtype == np.int16:
        samples = pcm_data.astype(np.float32) / 32768.0
    else:
        samples = pcm_data.astype(np.float32)

    # Mu-law compression
    MU = 255.0
    sign = np.sign(samples)
    magnitude = np.log1p(MU * np.abs(samples)) / np.log1p(MU)
    mulaw = sign * magnitude

    # Convert to 8-bit unsigned
    mulaw_bytes = ((mulaw + 1) * 127.5).astype(np.uint8)
    return mulaw_bytes.tobytes()


def mulaw_to_pcm(mulaw_bytes: bytes) -> np.ndarray:
    """Convert mu-law bytes to PCM float32."""
    mulaw = np.frombuffer(mulaw_bytes, dtype=np.uint8)

    # Convert from 8-bit unsigned to -1, 1
    mulaw_float = (mulaw.astype(np.float32) / 127.5) - 1

    # Mu-law expansion
    MU = 255.0
    sign = np.sign(mulaw_float)
    magnitude = (np.exp(np.abs(mulaw_float) * np.log1p(MU)) - 1) / MU
    pcm = sign * magnitude

    return pcm


async def stream_conversation():
    """Stream audio to/from the conversation API."""

    session_id = str(uuid.uuid4())
    print(f"Session ID: {session_id}")
    print(f"Connecting to {WS_URL}...")

    try:
        async with websockets.connect(WS_URL) as ws:
            print("Connected!")

            # Send start message
            start_msg = {
                "type": "start",
                "websocket_id": session_id
            }
            await ws.send(json.dumps(start_msg))
            print("Sent start message")

            # Audio playback queue
            audio_queue = asyncio.Queue()

            async def play_audio():
                """Play received audio."""
                while True:
                    audio_data = await audio_queue.get()
                    if audio_data is None:
                        break
                    try:
                        sd.play(audio_data, OUTPUT_SAMPLE_RATE)
                        sd.wait()
                    except Exception as e:
                        print(f"Playback error: {e}")

            async def receive_messages():
                """Receive and process messages from server."""
                try:
                    async for message in ws:
                        try:
                            data = json.loads(message)
                            msg_type = data.get("type", "")

                            if msg_type == "send_input":
                                # Audio response from server
                                audio_b64 = data.get("data", "")
                                if audio_b64:
                                    audio_bytes = base64.b64decode(audio_b64)
                                    audio_pcm = mulaw_to_pcm(audio_bytes)
                                    await audio_queue.put(audio_pcm)
                                    print(f"Received audio: {len(audio_bytes)} bytes")

                            elif msg_type == "log":
                                print(f"[Server] {data.get('data', '')}")

                            elif msg_type == "error":
                                print(f"[Error] {data.get('data', '')}")

                            else:
                                print(f"[Unknown] {msg_type}: {data}")

                        except json.JSONDecodeError:
                            print(f"Non-JSON message: {message[:100]}...")

                except websockets.exceptions.ConnectionClosed:
                    print("Connection closed")

                await audio_queue.put(None)  # Signal playback to stop

            async def send_audio():
                """Record and send audio."""
                print("\nRecording... Press Ctrl+C to stop\n")

                chunk_samples = int(INPUT_SAMPLE_RATE * CHUNK_DURATION)

                try:
                    with sd.InputStream(
                        samplerate=INPUT_SAMPLE_RATE,
                        channels=1,
                        dtype=np.int16,
                        blocksize=chunk_samples
                    ) as stream:
                        while True:
                            audio_chunk, overflowed = stream.read(chunk_samples)
                            if overflowed:
                                print("Warning: audio buffer overflowed")

                            # Convert to mu-law and send
                            mulaw_data = pcm_to_mulaw(audio_chunk.flatten())
                            audio_b64 = base64.b64encode(mulaw_data).decode()

                            msg = {
                                "type": "send_input",
                                "data": audio_b64
                            }
                            await ws.send(json.dumps(msg))

                            await asyncio.sleep(CHUNK_DURATION * 0.9)

                except KeyboardInterrupt:
                    print("\nStopping recording...")

            # Run all tasks
            playback_task = asyncio.create_task(play_audio())
            receive_task = asyncio.create_task(receive_messages())

            try:
                await send_audio()
            except KeyboardInterrupt:
                pass

            receive_task.cancel()
            playback_task.cancel()

    except Exception as e:
        print(f"Connection error: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("WebSocket Client for Audio Streaming API")
    print("=" * 60)
    print("")
    print("This example demonstrates programmatic WebSocket access.")
    print("Audio is recorded from your microphone and sent to the server.")
    print("Responses are played back through your speakers.")
    print("")
    print("Press Ctrl+C to exit")
    print("=" * 60)

    try:
        asyncio.run(stream_conversation())
    except KeyboardInterrupt:
        print("\nExiting...")
