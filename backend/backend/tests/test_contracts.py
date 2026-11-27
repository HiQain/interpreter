from __future__ import annotations

import unittest

from interpreter.contracts import VoiceChunk


class ContractTests(unittest.TestCase):
    def test_voice_chunk_carries_streaming_audio_metadata(self):
        chunk = VoiceChunk(
            provider="local_piper",
            audio=b"pcm-audio",
            sample_rate=44100,
            channels=1,
            encoding="pcm_s16le",
            chunk_index=3,
            is_final=False,
        )

        self.assertEqual(chunk.provider, "local_piper")
        self.assertEqual(chunk.audio, b"pcm-audio")
        self.assertEqual(chunk.sample_rate, 44100)
        self.assertEqual(chunk.channels, 1)
        self.assertEqual(chunk.encoding, "pcm_s16le")
        self.assertEqual(chunk.chunk_index, 3)
        self.assertFalse(chunk.is_final)


if __name__ == "__main__":
    unittest.main()
