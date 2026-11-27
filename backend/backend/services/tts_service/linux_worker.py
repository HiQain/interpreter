import base64
import io
import os
import time
import wave

from piper.config import SynthesisConfig
from piper.voice import PiperVoice
from services.tts_service.worker import TTSWorker


class LinuxPiperWorker(TTSWorker):
    def __init__(self):
        super().__init__()

        self.model_path = os.getenv(
            "PIPER_MODEL",
            "/workspace/meduno-piper-test-d5bmn1p0/en_US-lessac-medium.onnx",
        )
        self.config_path = os.getenv(
            "PIPER_CONFIG",
            "/workspace/meduno-piper-test-d5bmn1p0/en_US-lessac-medium.onnx.json",
        )

        print("[TTS] Loading Piper into memory...", flush=True)
        self.linux_voice = PiperVoice.load(
            self.model_path,
            config_path=self.config_path,
            use_cuda=False,
        )
        self.synthesis_config = SynthesisConfig(
            length_scale=float(os.getenv("TTS_LENGTH_SCALE", "1.25")),
            volume=float(os.getenv("TTS_VOLUME", "1.0")),
        )
        print(
            f"[TTS] Piper ready. length_scale={self.synthesis_config.length_scale}",
            flush=True,
        )

    def synthesize_text(self, text):
        text = (text or "").strip()
        if not text:
            return {}

        started = time.perf_counter()
        buffer = io.BytesIO()

        with wave.open(buffer, "wb") as output:
            self.linux_voice.synthesize_wav(
                text,
                output,
                syn_config=self.synthesis_config,
            )

        wav_bytes = buffer.getvalue()

        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if audio.getnframes() <= 0:
                raise RuntimeError("Piper produced empty audio")
            sample_rate = audio.getframerate()
            channels = audio.getnchannels()

        print(
            f"[TTS] seconds={time.perf_counter() - started:.2f} "
            f"wav_bytes={len(wav_bytes)}",
            flush=True,
        )

        return {
            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "format": "wav",
            "sample_rate": sample_rate,
            "channels": channels,
            "audio": "",
        }


if __name__ == "__main__":
    LinuxPiperWorker().run()
