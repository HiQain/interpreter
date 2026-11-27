from types import SimpleNamespace

import numpy as np
import whisper


class WhisperModel:
    def __init__(self, model_name, device="cuda", compute_type=None):
        self.model = whisper.load_model(model_name, device=device, download_root="/workspace/meduno-model-cache/whisper")

    def transcribe(self, audio, **kwargs):
        audio = np.asarray(audio, dtype=np.float32)

        result = self.model.transcribe(
            audio,
            language="ur",
            task="translate",
            fp16=(next(self.model.parameters()).device.type == "cuda"),
            temperature=0.0,
            beam_size=1,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.2,
            logprob_threshold=-1.2,
            no_speech_threshold=0.55,
        )

        segments = [
            SimpleNamespace(text=segment["text"])
            for segment in result.get("segments", [])
        ]

        return segments, SimpleNamespace(language="en")