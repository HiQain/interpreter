from __future__ import annotations

import unittest

from interpreter.engines import (
    StreamingVoiceEngine,
    VoiceEngine,
)
from interpreter.providers.request_aware import (
    BackendAudio,
    RoutedVoiceEngine,
)


class StreamingBackend:
    def __call__(self, text):
        return BackendAudio(
            audio=b"wav",
            sample_rate=44100,
        )

    def stream(self, text, emit_chunk):
        return BackendAudio(
            audio=b"wav",
            sample_rate=44100,
        )


class EngineProtocolTests(unittest.TestCase):
    def test_streaming_voice_engine_is_optional_protocol(self):
        engine = RoutedVoiceEngine(
            "local_piper",
            {"ur": StreamingBackend()},
        )

        self.assertIsInstance(engine, VoiceEngine)
        self.assertIsInstance(engine, StreamingVoiceEngine)


if __name__ == "__main__":
    unittest.main()
