#!/usr/bin/env python3
"""FastRTC Echo Test - Verify WebRTC functionality

Run this to confirm FastRTC is working properly before integration.
Access at http://localhost:5008
"""

import numpy as np
from fastrtc import Stream, StreamHandler

class EchoHandler(StreamHandler):
    """Simple echo handler - returns received audio back to the user."""

    def __init__(self):
        super().__init__()
        self.audio_buffer = []

    def receive(self, frame: tuple[int, np.ndarray]) -> None:
        """Store incoming audio frame."""
        self.audio_buffer.append(frame)

    def emit(self):
        """Return buffered audio frames."""
        if self.audio_buffer:
            return self.audio_buffer.pop(0)
        return None

    def copy(self) -> "EchoHandler":
        """Create a new instance for each connection."""
        return EchoHandler()

stream = Stream(
    handler=EchoHandler(),
    modality="audio",
    mode="send-receive"
)

if __name__ == "__main__":
    print("=" * 60)
    print("FastRTC Echo Test")
    print("=" * 60)
    print("Access at: http://localhost:5008")
    print("Or from network: http://<your-ip>:5008")
    print("-" * 60)
    print("1. Click 'Start' to begin")
    print("2. Speak into microphone")
    print("3. You should hear your voice echoed back")
    print("-" * 60)
    print("Press Ctrl+C to stop")
    print("=" * 60)
    stream.ui.launch(server_port=5008, server_name="0.0.0.0", share=False)
