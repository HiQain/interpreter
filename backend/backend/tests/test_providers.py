import base64
import unittest
from unittest.mock import patch

from interpreter.contracts import (
    AudioRequest,
    RequestContext,
    TextRequest,
)
from interpreter.providers.local import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
)
from interpreter.providers.remote import (
    RemoteASREngine,
    RemoteProviderError,
    RemoteVoiceEngine,
)


def context():
    return RequestContext(
        session_id="session-1",
        participant_id="patient-1",
        sequence=1,
        source_language="ur",
        target_language="en",
        trace_id="trace-1",
    )


class LocalProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_asr(self):
        engine = LocalASREngine(
            "test-asr",
            lambda request: "میرا نام شعیب ہے",
        )
        result = await engine.recognize(
            AudioRequest(
                context=context(),
                pcm=b"\x00\x00",
                sample_rate=16000,
            )
        )
        self.assertEqual(result.provider, "test-asr")
        self.assertIn("شعیب", result.text)

    async def test_local_translation(self):
        engine = LocalTranslationEngine(
            "test-mt",
            lambda request: "My name is Shoaib.",
        )
        result = await engine.translate(
            TextRequest(
                context=context(),
                text="میرا نام شعیب ہے",
            )
        )
        self.assertEqual(result.text, "My name is Shoaib.")

    async def test_local_voice(self):
        engine = LocalVoiceEngine(
            "test-voice",
            lambda request: b"RIFF-test",
        )
        result = await engine.synthesize(
            TextRequest(
                context=context(),
                text="Hello",
            )
        )
        self.assertEqual(result.audio, b"RIFF-test")


class RemoteProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_remote_asr_contract(self):
        engine = RemoteASREngine(
            "runpod-asr",
            "https://gpu.example/asr",
        )

        with patch.object(
            engine,
            "_post",
            return_value={
                "text": "میرا نام شعیب ہے",
                "detected_language": "ur",
                "confidence": 0.95,
            },
        ):
            result = await engine.recognize(
                AudioRequest(
                    context=context(),
                    pcm=b"\x01\x02",
                    sample_rate=16000,
                )
            )

        self.assertEqual(result.detected_language, "ur")
        self.assertEqual(result.confidence, 0.95)

    async def test_remote_voice_rejects_missing_audio(self):
        engine = RemoteVoiceEngine(
            "runpod-voice",
            "https://gpu.example/voice",
        )

        with patch.object(
            engine,
            "_post",
            return_value={},
        ):
            with self.assertRaises(RemoteProviderError):
                await engine.synthesize(
                    TextRequest(
                        context=context(),
                        text="Hello",
                    )
                )

    async def test_remote_voice_decodes_audio(self):
        engine = RemoteVoiceEngine(
            "runpod-voice",
            "https://gpu.example/voice",
        )

        with patch.object(
            engine,
            "_post",
            return_value={
                "audio_b64": base64.b64encode(
                    b"RIFF-test"
                ).decode("ascii"),
                "sample_rate": 24000,
                "channels": 1,
                "encoding": "wav",
            },
        ):
            result = await engine.synthesize(
                TextRequest(
                    context=context(),
                    text="Hello",
                )
            )

        self.assertEqual(result.audio, b"RIFF-test")
        self.assertEqual(result.sample_rate, 24000)


if __name__ == "__main__":
    unittest.main()
