from __future__ import annotations

import base64
import json
import io
import threading
import unittest
import wave
from contextlib import nullcontext
from pathlib import Path

from interpreter.providers.model_backends import (
    LazyNLLBBackend,
    LazyPiperVoiceBackend,
    LazyParlerVoiceBackend,
    ParlerSubprocessSynthesizer,
    normalize_parler_text,
    LazyResource,
    LazyWhisperBackend,
    LazyFasterWhisperBackend,
    ModelInferenceError,
)
from interpreter.providers.request_aware import BackendAudio


class FakeWhisper:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return {
            "text": "میرا نام شعیب ہے",
            "language": "ur",
        }


class FakeFasterSegment:
    def __init__(
        self,
        text,
        *,
        no_speech_prob=0.0,
        avg_logprob=0.0,
        compression_ratio=1.0,
    ):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob
        self.compression_ratio = compression_ratio


class FakeFasterInfo:
    def __init__(self, language="ur"):
        self.language = language


class FakeFasterWhisper:
    def __init__(self, segments=None, language="ur"):
        self.calls = []
        self.drained = 0
        self._segments = (
            segments
            if segments is not None
            else [FakeFasterSegment("میرا نام شعیب ہے")]
        )
        self._language = language

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))

        def stream():
            for segment in self._segments:
                self.drained += 1
                yield segment

        return stream(), FakeFasterInfo(self._language)


class FakeInputs(dict):
    def __init__(self):
        super().__init__(input_ids=[1])
        self.device = None

    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    def __init__(self):
        self.src_lang = None
        self.inputs = FakeInputs()
        self.target_codes = []

    def convert_tokens_to_ids(self, code):
        self.target_codes.append(code)
        return 42

    def __call__(self, text, **kwargs):
        self.text = text
        return self.inputs

    def batch_decode(self, generated, **kwargs):
        return ["My name is Shoaib"]


class FakeModel:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [[1, 2, 3]]


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


class FakeVoice:
    def __init__(self):
        self.calls = []

    def synthesize_wav(
        self,
        text,
        output,
        syn_config=None,
    ):
        self.calls.append((text, syn_config))
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(22050)
        output.writeframes(b"\x01\x00" * 2205)


class ModelBackendTests(unittest.TestCase):
    def test_parler_text_strips_terminal_urdu_full_stop(self):
        self.assertEqual(
            normalize_parler_text("میرا نام شعیب ہے۔"),
            "میرا نام شعیب ہے",
        )

    def test_lazy_resource_loads_only_once(self):
        calls = []
        resource = LazyResource(
            lambda: calls.append("load") or object(),
            resource_name="test",
        )

        first = resource.get()
        second = resource.get()

        self.assertIs(first, second)
        self.assertEqual(calls, ["load"])

    def test_lazy_resource_close_releases_and_reloads(self):
        resources = []

        class CloseableResource:
            def __init__(self):
                self.closed = 0

            def close(self):
                self.closed += 1

        def load():
            value = CloseableResource()
            resources.append(value)
            return value

        resource = LazyResource(
            load,
            resource_name="test",
        )
        first = resource.get()

        resource.close()
        resource.close()

        self.assertEqual(first.closed, 1)
        self.assertFalse(resource.loaded)
        self.assertIsNot(resource.get(), first)
        self.assertEqual(len(resources), 2)

    def test_parler_close_terminates_attached_process(self):
        class FakeProcess:
            stdin = None

            def __init__(self):
                self.returncode = None
                self.terminate_calls = 0

            def poll(self):
                return self.returncode

            def terminate(self):
                self.terminate_calls += 1
                self.returncode = 0

            def wait(self, timeout=None):
                return self.returncode

        process = FakeProcess()
        synthesizer = ParlerSubprocessSynthesizer(
            python_executable="python",
            model_name="test/parler",
        )
        synthesizer.process = process

        synthesizer.close()
        synthesizer.close()

        self.assertIsNone(synthesizer.process)
        self.assertEqual(process.terminate_calls, 1)

    def test_lazy_parler_close_releases_loaded_worker(self):
        class CloseableSynthesizer:
            def __init__(self):
                self.closed = 0

            def __call__(self, text):
                return BackendAudio(
                    audio=b"voice",
                    sample_rate=24000,
                )

            def close(self):
                self.closed += 1

        synthesizer = CloseableSynthesizer()
        backend = LazyParlerVoiceBackend(
            model_name="test/parler",
            synthesizer_loader=(
                lambda model_name: synthesizer
            ),
        )

        backend("hello")
        backend.close()
        backend.close()

        self.assertEqual(synthesizer.closed, 1)
        self.assertFalse(backend.loaded)

    def test_whisper_is_lazy_and_uses_transcribe_task(self):
        model = FakeWhisper()
        loads = []

        backend = LazyWhisperBackend(
            model_name="large-v3",
            device="cpu",
            model_loader=lambda *args: (
                loads.append(args) or model
            ),
            audio_converter=lambda pcm, sr, channels: [
                0.1,
            ],
        )

        self.assertFalse(backend.loaded)

        result = backend(
            pcm=b"\x01\x00",
            sample_rate=48000,
            channels=1,
            language="ur",
        )

        self.assertTrue(backend.loaded)
        self.assertEqual(len(loads), 1)
        self.assertEqual(
            model.calls[0][1]["language"],
            "ur",
        )
        self.assertEqual(
            model.calls[0][1]["task"],
            "transcribe",
        )
        self.assertEqual(
            result.text,
            "میرا نام شعیب ہے",
        )
        self.assertNotIn(
            "initial_prompt",
            model.calls[0][1],
        )

    def test_whisper_forwards_non_empty_initial_prompt(self):
        model = FakeWhisper()
        backend = LazyWhisperBackend(
            model_loader=lambda *args: model,
            audio_converter=lambda *args: [0.1],
        )

        backend(
            pcm=b"\x01\x00",
            sample_rate=16000,
            channels=1,
            language="ur",
            initial_prompt=(
                "طبی مشاورت۔ اہم نام اور اصطلاحات: شعیب احمد"
            ),
        )

        self.assertEqual(
            model.calls[0][1]["initial_prompt"],
            "طبی مشاورت۔ اہم نام اور اصطلاحات: شعیب احمد",
        )

    def test_whisper_model_is_reused(self):
        model = FakeWhisper()
        loads = []

        backend = LazyWhisperBackend(
            model_loader=lambda *args: (
                loads.append(1) or model
            ),
            audio_converter=lambda *args: [0.1],
        )

        for language in ("ur", "en"):
            backend(
                pcm=b"\x01\x00",
                sample_rate=16000,
                channels=1,
                language=language,
            )

        self.assertEqual(loads, [1])
        self.assertEqual(len(model.calls), 2)

    def test_faster_whisper_is_lazy_and_transcribes(self):
        model = FakeFasterWhisper()
        loads = []

        backend = LazyFasterWhisperBackend(
            model_name="large-v3",
            device="cuda",
            compute_type="float16",
            model_loader=lambda *args: (
                loads.append(args) or model
            ),
            audio_converter=lambda pcm, sr, channels: [0.1],
        )

        self.assertFalse(backend.loaded)

        result = backend(
            pcm=bytes([1, 0]),
            sample_rate=48000,
            channels=1,
            language="ur",
        )

        self.assertTrue(backend.loaded)
        self.assertEqual(
            loads,
            [("large-v3", "cuda", None, "float16")],
        )
        self.assertEqual(result.text, "میرا نام شعیب ہے")
        self.assertEqual(result.detected_language, "ur")
        # The generator must be consumed, or no inference ran.
        self.assertEqual(model.drained, 1)

    def test_faster_whisper_matches_whisper_decode_options(self):
        model = FakeFasterWhisper()
        backend = LazyFasterWhisperBackend(
            model_loader=lambda *args: model,
            audio_converter=lambda *args: [0.1],
        )

        backend(
            pcm=bytes([1, 0]),
            sample_rate=16000,
            channels=1,
            language="ur",
        )

        options = model.calls[0][1]
        self.assertEqual(options["task"], "transcribe")
        self.assertEqual(options["language"], "ur")
        self.assertEqual(options["beam_size"], 1)
        self.assertEqual(options["temperature"], 0.0)
        self.assertFalse(options["condition_on_previous_text"])
        # Segmentation already gated the audio.
        self.assertFalse(options["vad_filter"])
        self.assertNotIn("initial_prompt", options)

    def test_faster_whisper_forwards_initial_prompt(self):
        model = FakeFasterWhisper()
        backend = LazyFasterWhisperBackend(
            model_loader=lambda *args: model,
            audio_converter=lambda *args: [0.1],
        )

        backend(
            pcm=bytes([1, 0]),
            sample_rate=16000,
            channels=1,
            language="ur",
            initial_prompt="طبی مشاورت: شعیب احمد",
        )

        self.assertEqual(
            model.calls[0][1]["initial_prompt"],
            "طبی مشاورت: شعیب احمد",
        )

    def test_faster_whisper_filters_hallucinated_segments(self):
        model = FakeFasterWhisper(
            segments=[
                FakeFasterSegment("اصل بات یہ ہے"),
                # Filler on near-silence: the filter drops a
                # segment only when the model both hears no voice
                # and is unsure of what it wrote.
                FakeFasterSegment(
                    " شکریہ",
                    no_speech_prob=0.95,
                    avg_logprob=-1.5,
                ),
            ],
        )
        backend = LazyFasterWhisperBackend(
            model_loader=lambda *args: model,
            audio_converter=lambda *args: [0.1],
        )

        result = backend(
            pcm=bytes([1, 0]),
            sample_rate=16000,
            channels=1,
            language="ur",
        )

        self.assertEqual(result.text, "اصل بات یہ ہے")

    def test_faster_whisper_keeps_quiet_but_confident_speech(self):
        model = FakeFasterWhisper(
            segments=[
                # A softly spoken patient reads as low voice presence,
                # but the model is confident in the words.
                FakeFasterSegment(
                    "مجھے درد ہو رہا ہے",
                    no_speech_prob=0.9,
                    avg_logprob=-0.2,
                ),
            ],
        )
        backend = LazyFasterWhisperBackend(
            model_loader=lambda *args: model,
            audio_converter=lambda *args: [0.1],
        )

        result = backend(
            pcm=bytes([1, 0]),
            sample_rate=16000,
            channels=1,
            language="ur",
        )

        self.assertEqual(result.text, "مجھے درد ہو رہا ہے")

    def test_faster_whisper_model_is_reused(self):
        model = FakeFasterWhisper()
        loads = []

        backend = LazyFasterWhisperBackend(
            model_loader=lambda *args: (
                loads.append(1) or model
            ),
            audio_converter=lambda *args: [0.1],
        )

        for language in ("ur", "en"):
            backend(
                pcm=bytes([1, 0]),
                sample_rate=16000,
                channels=1,
                language=language,
            )

        self.assertEqual(loads, [1])
        self.assertEqual(len(model.calls), 2)

    def test_faster_whisper_rejects_empty_configuration(self):
        with self.assertRaises(ValueError):
            LazyFasterWhisperBackend(model_name="  ")
        with self.assertRaises(ValueError):
            LazyFasterWhisperBackend(compute_type=" ")

    def test_nllb_uses_request_language_pair(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()
        backend = LazyNLLBBackend(
            runtime_loader=lambda *args: (
                FakeTorch,
                tokenizer,
                model,
            ),
        )

        result = backend(
            text="میرا نام شعیب ہے",
            source_language="urd_Arab",
            target_language="eng_Latn",
        )

        self.assertEqual(result, "My name is Shoaib")
        self.assertEqual(
            tokenizer.src_lang,
            "urd_Arab",
        )
        self.assertEqual(
            tokenizer.target_codes,
            ["eng_Latn"],
        )
        self.assertEqual(
            model.calls[0]["forced_bos_token_id"],
            42,
        )

    def test_nllb_runtime_is_loaded_once(self):
        loads = []
        tokenizer = FakeTokenizer()
        model = FakeModel()
        backend = LazyNLLBBackend(
            runtime_loader=lambda *args: (
                loads.append(1)
                or (FakeTorch, tokenizer, model)
            ),
        )

        backend(
            text="one",
            source_language="eng_Latn",
            target_language="urd_Arab",
        )
        backend(
            text="two",
            source_language="urd_Arab",
            target_language="eng_Latn",
        )

        self.assertEqual(loads, [1])

    def test_parler_subprocess_is_persistent_and_returns_audio(self):
        starts = []

        class FakeStdin:
            def __init__(self):
                self.writes = []

            def write(self, value):
                self.writes.append(value)

            def flush(self):
                pass

        class FakeStdout:
            def __init__(self):
                self.responses = [
                    json.dumps({
                        "audio_b64": base64.b64encode(
                            b"first-wav"
                        ).decode("ascii"),
                        "sample_rate": 44100,
                        "channels": 1,
                        "encoding": "wav",
                        "duration_ms": 100,
                    }) + "\n",
                    json.dumps({
                        "audio_b64": base64.b64encode(
                            b"second-wav"
                        ).decode("ascii"),
                        "sample_rate": 44100,
                        "channels": 1,
                        "encoding": "wav",
                        "duration_ms": 120,
                    }) + "\n",
                ]

            def readline(self):
                return self.responses.pop(0)

        class FakeProcess:
            def __init__(self):
                self.stdin = FakeStdin()
                self.stdout = FakeStdout()

            def poll(self):
                return None

        process = FakeProcess()

        def process_factory(command):
            starts.append(command)
            return process

        synthesizer = ParlerSubprocessSynthesizer(
            python_executable="/venv/bin/python",
            model_name="ai4bharat/indic-parler-tts",
            description="Natural Pakistani Urdu voice",
            process_factory=process_factory,
        )

        first = synthesizer("میرا نام شعیب ہے")
        second = synthesizer("آپ کیسے ہیں")

        self.assertEqual(len(starts), 1)
        self.assertEqual(first.audio, b"first-wav")
        self.assertEqual(second.audio, b"second-wav")
        self.assertEqual(first.sample_rate, 44100)

        sent = [
            json.loads(value)
            for value in process.stdin.writes
        ]
        self.assertEqual(
            [item["text"] for item in sent],
            ["میرا نام شعیب ہے", "آپ کیسے ہیں"],
        )

    def test_parler_subprocess_streams_chunks_and_returns_final_audio(self):
        class FakeStdin:
            def __init__(self):
                self.writes = []

            def write(self, value):
                self.writes.append(value)

            def flush(self):
                pass

        class FakeStdout:
            def __init__(self):
                self.responses = [
                    json.dumps({
                        "type": "chunk",
                        "audio_b64": base64.b64encode(
                            b"pcm-one"
                        ).decode("ascii"),
                        "sample_rate": 44100,
                        "channels": 1,
                        "encoding": "pcm_s16le",
                        "chunk_index": 0,
                        "is_final": False,
                    }) + "\n",
                    json.dumps({
                        "type": "chunk",
                        "audio_b64": base64.b64encode(
                            b"pcm-two"
                        ).decode("ascii"),
                        "sample_rate": 44100,
                        "channels": 1,
                        "encoding": "pcm_s16le",
                        "chunk_index": 1,
                        "is_final": False,
                    }) + "\n",
                    json.dumps({
                        "type": "done",
                        "audio_b64": base64.b64encode(
                            b"final-wav"
                        ).decode("ascii"),
                        "sample_rate": 44100,
                        "channels": 1,
                        "encoding": "wav",
                        "duration_ms": 200,
                        "is_final": True,
                    }) + "\n",
                ]

            def readline(self):
                return self.responses.pop(0)

        class FakeProcess:
            def __init__(self):
                self.stdin = FakeStdin()
                self.stdout = FakeStdout()

            def poll(self):
                return None

        process = FakeProcess()

        synthesizer = ParlerSubprocessSynthesizer(
            python_executable="/venv/bin/python",
            model_name="ai4bharat/indic-parler-tts",
            process_factory=lambda command: process,
        )

        emitted = []

        result = synthesizer.stream(
            "میرا نام شعیب ہے",
            lambda chunk, chunk_index: emitted.append(
                (chunk, chunk_index)
            ),
        )

        self.assertEqual(
            [index for _, index in emitted],
            [0, 1],
        )
        self.assertEqual(
            [chunk.audio for chunk, _ in emitted],
            [b"pcm-one", b"pcm-two"],
        )
        self.assertEqual(
            [chunk.encoding for chunk, _ in emitted],
            ["pcm_s16le", "pcm_s16le"],
        )

        self.assertEqual(result.audio, b"final-wav")
        self.assertEqual(result.encoding, "wav")
        self.assertEqual(result.duration_ms, 200)

        sent = json.loads(process.stdin.writes[0])
        self.assertEqual(sent["text"], "میرا نام شعیب ہے")
        self.assertTrue(sent["stream"])

    def test_parler_subprocess_timeout_restarts_worker(self):
        class FakeStdin:
            def __init__(self):
                self.writes = []

            def write(self, value):
                self.writes.append(value)

            def flush(self):
                pass

            def close(self):
                pass

        class BlockingStdout:
            def __init__(self, stopped):
                self.stopped = stopped

            def readline(self):
                self.stopped.wait()
                return ""

        class SuccessStdout:
            def readline(self):
                return json.dumps({
                    "audio_b64": base64.b64encode(
                        b"recovered-wav"
                    ).decode("ascii"),
                    "sample_rate": 44100,
                    "channels": 1,
                    "encoding": "wav",
                    "duration_ms": 100,
                }) + "\n"

        class FakeProcess:
            def __init__(self, stdout):
                self.stdin = FakeStdin()
                self.stdout = stdout
                self.terminated = False

            def poll(self):
                return 1 if self.terminated else None

            def terminate(self):
                self.terminated = True
                stopped.set()

            def wait(self, timeout=None):
                return 1

        stopped = threading.Event()
        blocked = FakeProcess(BlockingStdout(stopped))
        recovered = FakeProcess(SuccessStdout())
        processes = [blocked, recovered]
        starts = []

        def process_factory(command):
            starts.append(command)
            return processes.pop(0)

        synthesizer = ParlerSubprocessSynthesizer(
            python_executable="/venv/bin/python",
            model_name="ai4bharat/indic-parler-tts",
            response_timeout_seconds=0.02,
            process_factory=process_factory,
        )

        with self.assertRaisesRegex(
            ModelInferenceError,
            "timed out after 0.02 seconds",
        ):
            synthesizer("پہلی درخواست")

        self.assertTrue(blocked.terminated)
        self.assertIsNone(synthesizer.process)

        result = synthesizer("دوسری درخواست")

        self.assertEqual(result.audio, b"recovered-wav")
        self.assertEqual(len(starts), 2)

    def test_parler_stream_timeout_discards_worker(self):
        stopped = threading.Event()

        class FakeStdin:
            def write(self, value):
                pass

            def flush(self):
                pass

            def close(self):
                pass

        class FakeStdout:
            def readline(self):
                stopped.wait()
                return ""

        class FakeProcess:
            def __init__(self):
                self.stdin = FakeStdin()
                self.stdout = FakeStdout()
                self.terminated = False

            def poll(self):
                return 1 if self.terminated else None

            def terminate(self):
                self.terminated = True
                stopped.set()

            def wait(self, timeout=None):
                return 1

        process = FakeProcess()
        synthesizer = ParlerSubprocessSynthesizer(
            python_executable="/venv/bin/python",
            model_name="ai4bharat/indic-parler-tts",
            response_timeout_seconds=0.02,
            process_factory=lambda command: process,
        )

        with self.assertRaisesRegex(
            ModelInferenceError,
            "timed out after 0.02 seconds",
        ):
            synthesizer.stream(
                "رکی ہوئی آواز",
                lambda chunk, index: None,
            )

        self.assertTrue(process.terminated)
        self.assertIsNone(synthesizer.process)

    def test_parler_subprocess_launches_worker_by_absolute_script_path(self):
        starts = []

        class FakeStdin:
            def write(self, value):
                pass

            def flush(self):
                pass

        class FakeStdout:
            def readline(self):
                return json.dumps({
                    "audio_b64": base64.b64encode(
                        b"wav"
                    ).decode("ascii"),
                    "sample_rate": 44100,
                    "channels": 1,
                    "encoding": "wav",
                    "duration_ms": 100,
                }) + "\n"

        class FakeProcess:
            def __init__(self):
                self.stdin = FakeStdin()
                self.stdout = FakeStdout()

            def poll(self):
                return None

        def process_factory(command):
            starts.append(command)
            return FakeProcess()

        synthesizer = ParlerSubprocessSynthesizer(
            python_executable="/venv/bin/python",
            model_name="ai4bharat/indic-parler-tts",
            process_factory=process_factory,
        )

        synthesizer("میرا نام شعیب ہے")

        command = starts[0]

        self.assertEqual(command[0], "/venv/bin/python")
        self.assertEqual(command[1], "-u")
        self.assertNotIn("-m", command)

        worker_path = Path(command[2])

        self.assertTrue(worker_path.is_absolute())
        self.assertEqual(
            worker_path.name,
            "parler_worker.py",
        )
        self.assertEqual(
            worker_path.parent.name,
            "providers",
        )

    def test_parler_subprocess_forwards_device_to_worker(self):
        starts = []

        class FakeStdin:
            def write(self, value):
                pass

            def flush(self):
                pass

        class FakeStdout:
            def readline(self):
                return json.dumps({
                    "audio_b64": base64.b64encode(b"wav").decode("ascii"),
                    "sample_rate": 44100,
                    "channels": 1,
                    "encoding": "wav",
                    "duration_ms": 100,
                }) + "\n"

        class FakeProcess:
            def __init__(self):
                self.stdin = FakeStdin()
                self.stdout = FakeStdout()

            def poll(self):
                return None

        def process_factory(command):
            starts.append(command)
            return FakeProcess()

        synthesizer = ParlerSubprocessSynthesizer(
            python_executable="/venv/bin/python",
            model_name="ai4bharat/indic-parler-tts",
            device="cuda",
            process_factory=process_factory,
        )

        synthesizer("میرا نام شعیب ہے")

        command = starts[0]
        device_index = command.index("--device")

        self.assertEqual(
            command[device_index + 1],
            "cuda",
        )

    def test_parler_voice_is_lazy_and_normalizes_terminal_punctuation(self):
        loads = []
        calls = []

        def loader(model_name):
            loads.append(model_name)

            def synthesize(text):
                calls.append(text)
                return BackendAudio(
                    audio=b"urdu-wav",
                    sample_rate=44100,
                    channels=1,
                    encoding="wav",
                    duration_ms=100,
                )

            return synthesize

        backend = LazyParlerVoiceBackend(
            model_name="ai4bharat/indic-parler-tts",
            synthesizer_loader=loader,
        )

        self.assertFalse(backend.loaded)

        result = backend("میرا نام شعیب ہے۔")

        self.assertTrue(backend.loaded)
        self.assertEqual(
            loads,
            ["ai4bharat/indic-parler-tts"],
        )
        self.assertEqual(
            calls,
            ["میرا نام شعیب ہے"],
        )
        self.assertEqual(result.audio, b"urdu-wav")
        self.assertEqual(result.sample_rate, 44100)

    def test_parler_voice_streams_and_normalizes_terminal_punctuation(self):
        loads = []
        stream_calls = []
        emitted = []

        class FakeSynthesizer:
            def __call__(self, text):
                raise AssertionError(
                    "non-streaming synthesis should not be used"
                )

            def stream(self, text, emit_chunk):
                stream_calls.append(text)

                emit_chunk(
                    BackendAudio(
                        audio=b"pcm-one",
                        sample_rate=44100,
                        channels=1,
                        encoding="pcm_s16le",
                        duration_ms=0,
                    ),
                    0,
                )

                return BackendAudio(
                    audio=b"final-wav",
                    sample_rate=44100,
                    channels=1,
                    encoding="wav",
                    duration_ms=120,
                )

        synthesizer = FakeSynthesizer()

        backend = LazyParlerVoiceBackend(
            model_name="ai4bharat/indic-parler-tts",
            synthesizer_loader=lambda model_name: (
                loads.append(model_name) or synthesizer
            ),
        )

        result = backend.stream(
            "میرا نام شعیب ہے۔",
            lambda chunk, chunk_index: emitted.append(
                (chunk, chunk_index)
            ),
        )

        self.assertEqual(
            loads,
            ["ai4bharat/indic-parler-tts"],
        )
        self.assertEqual(
            stream_calls,
            ["میرا نام شعیب ہے"],
        )
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0][0].audio, b"pcm-one")
        self.assertEqual(emitted[0][1], 0)
        self.assertEqual(result.audio, b"final-wav")
        self.assertEqual(result.encoding, "wav")

    def test_piper_stream_emits_pcm_before_next_sentence(self):
        from types import SimpleNamespace
        import numpy as np

        emitted = []
        loads = []
        calls = []
        pcm_parts = [
            np.array([1, -2] * 120, dtype=np.int16),
            np.array([3, -4] * 120, dtype=np.int16),
        ]
        config = object()
        case = self

        class StreamingVoice:
            def synthesize(self, text, syn_config=None):
                calls.append((text, syn_config))
                for index, samples in enumerate(pcm_parts):
                    case.assertEqual(
                        len(emitted), index,
                        "Each chunk must be forwarded before requesting the next",
                    )
                    yield SimpleNamespace(
                        sample_rate=24000,
                        sample_width=2,
                        sample_channels=1,
                        audio_int16_array=samples,
                        audio_int16_bytes=samples.tobytes(),
                    )

            def synthesize_wav(self, *args, **kwargs):
                raise AssertionError("Streaming must not wait for full WAV synthesis")

        backend = LazyPiperVoiceBackend(
            model_path="/models/en.onnx",
            voice_loader=lambda *args: loads.append(args) or StreamingVoice(),
            synthesis_config_factory=lambda *args: config,
        )
        self.assertFalse(backend.loaded)

        result = backend.stream(
            "Hello. How are you?",
            lambda chunk, index: emitted.append((chunk, index)),
        )

        self.assertTrue(backend.loaded)
        self.assertEqual(len(loads), 1)
        self.assertEqual(calls, [("Hello. How are you?", config)])
        self.assertEqual(len(emitted), 2)

        for index, (chunk, chunk_index) in enumerate(emitted):
            self.assertIsInstance(chunk, BackendAudio)
            self.assertEqual(chunk_index, index)
            self.assertEqual(chunk.encoding, "pcm_s16le")
            self.assertEqual(chunk.sample_rate, 24000)
            self.assertEqual(chunk.channels, 1)
            self.assertEqual(
                chunk.audio, pcm_parts[index].astype("<i2").tobytes(),
            )

        self.assertEqual(result.encoding, "wav")
        self.assertEqual(result.sample_rate, 24000)
        self.assertEqual(result.channels, 1)
        self.assertEqual(result.duration_ms, 20)
        with wave.open(io.BytesIO(result.audio), "rb") as audio:
            self.assertEqual(audio.getsampwidth(), 2)
            self.assertEqual(audio.getframerate(), 24000)
            self.assertEqual(audio.getnchannels(), 1)
            self.assertEqual(
                audio.readframes(audio.getnframes()),
                b"".join(part.astype("<i2").tobytes() for part in pcm_parts),
            )

    def test_piper_voice_is_lazy_and_returns_wav(self):
        voice = FakeVoice()
        loads = []
        backend = LazyPiperVoiceBackend(
            model_path="/models/en.onnx",
            voice_loader=lambda *args: (
                loads.append(args) or voice
            ),
            synthesis_config_factory=(
                lambda length, volume: {
                    "length": length,
                    "volume": volume,
                }
            ),
        )

        self.assertFalse(backend.loaded)
        result = backend("Hello")

        self.assertTrue(backend.loaded)
        self.assertEqual(len(loads), 1)
        self.assertEqual(result.audio[:4], b"RIFF")
        self.assertEqual(result.sample_rate, 22050)
        self.assertEqual(result.channels, 1)
        self.assertEqual(result.duration_ms, 100)

    def test_piper_rejects_invalid_wav(self):
        class EmptyVoice:
            def synthesize_wav(
                self,
                text,
                output,
                syn_config=None,
            ):
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(22050)

        backend = LazyPiperVoiceBackend(
            model_path="/models/en.onnx",
            voice_loader=lambda *args: EmptyVoice(),
            synthesis_config_factory=lambda *args: {},
        )

        with self.assertRaises(ModelInferenceError):
            backend("Hello")


if __name__ == "__main__":
    unittest.main()


class FakeIndicProcessor:
    def __init__(self):
        self.preprocess_calls = []
        self.postprocess_calls = []

    def preprocess_batch(
        self,
        batch,
        *,
        src_lang,
        tgt_lang,
    ):
        self.preprocess_calls.append(
            (batch, src_lang, tgt_lang)
        )
        return ["processed-input"]

    def postprocess_batch(
        self,
        batch,
        *,
        lang,
    ):
        self.postprocess_calls.append(
            (batch, lang)
        )
        return ["My name is Shoaib"]


class IndicTrans2BackendTests(unittest.TestCase):
    def test_indictrans2_uses_request_language_pair(self):
        from interpreter.providers.model_backends import (
            LazyIndicTrans2Backend,
        )

        tokenizer = FakeTokenizer()
        model = FakeModel()
        processor = FakeIndicProcessor()
        loads = []

        backend = LazyIndicTrans2Backend(
            model_name="test-indictrans2",
            runtime_loader=lambda *args: (
                loads.append(args)
                or (
                    FakeTorch,
                    tokenizer,
                    model,
                    processor,
                )
            ),
        )

        self.assertFalse(backend.loaded)

        result = backend(
            text="میرا نام شعیب ہے",
            source_language="urd_Arab",
            target_language="eng_Latn",
        )

        self.assertTrue(backend.loaded)
        self.assertEqual(len(loads), 1)

        self.assertEqual(
            processor.preprocess_calls,
            [
                (
                    ["میرا نام شعیب ہے"],
                    "urd_Arab",
                    "eng_Latn",
                )
            ],
        )
        self.assertEqual(
            processor.postprocess_calls,
            [
                (
                    ["My name is Shoaib"],
                    "eng_Latn",
                )
            ],
        )
        self.assertEqual(
            result,
            "My name is Shoaib",
        )

    def test_indictrans2_runtime_is_loaded_once(self):
        from interpreter.providers.model_backends import (
            LazyIndicTrans2Backend,
        )

        tokenizer = FakeTokenizer()
        model = FakeModel()
        processor = FakeIndicProcessor()
        loads = []

        backend = LazyIndicTrans2Backend(
            model_name="test-indictrans2",
            runtime_loader=lambda *args: (
                loads.append(args)
                or (
                    FakeTorch,
                    tokenizer,
                    model,
                    processor,
                )
            ),
        )

        backend(
            text="one",
            source_language="urd_Arab",
            target_language="eng_Latn",
        )
        backend(
            text="two",
            source_language="eng_Latn",
            target_language="urd_Arab",
        )

        self.assertEqual(len(loads), 1)


class LongFakeInputs(dict):
    def __init__(self, token_count: int):
        super().__init__(input_ids=[list(range(token_count))])
        self.device = None

    def to(self, device):
        self.device = device
        return self


class LongFakeTokenizer(FakeTokenizer):
    def __init__(self, token_count: int):
        super().__init__()
        self.inputs = LongFakeInputs(token_count)


class TranslationTokenBudgetTests(unittest.TestCase):
    def test_short_input_keeps_the_configured_minimum(self):
        from interpreter.providers.model_backends import (
            translation_token_budget,
        )

        self.assertEqual(
            translation_token_budget(4, minimum=64),
            64,
        )

    def test_long_input_scales_past_the_minimum(self):
        from interpreter.providers.model_backends import (
            translation_token_budget,
        )

        budget = translation_token_budget(120, minimum=64)

        self.assertGreater(budget, 64)
        self.assertGreaterEqual(budget, 120)

    def test_budget_is_capped(self):
        from interpreter.providers.model_backends import (
            DEFAULT_TRANSLATION_TOKEN_CAP,
            translation_token_budget,
        )

        budget = translation_token_budget(100_000, minimum=64)

        self.assertEqual(budget, DEFAULT_TRANSLATION_TOKEN_CAP)

    def test_unknown_input_length_keeps_the_minimum(self):
        from interpreter.providers.model_backends import (
            translation_token_budget,
        )

        self.assertEqual(
            translation_token_budget(0, minimum=64),
            64,
        )


class TranslationTruncationTests(unittest.TestCase):
    def test_indictrans2_grows_token_budget_for_long_speech(self):
        from interpreter.providers.model_backends import (
            LazyIndicTrans2Backend,
            translation_token_budget,
        )

        tokenizer = LongFakeTokenizer(180)
        model = FakeModel()
        backend = LazyIndicTrans2Backend(
            model_name="test-indictrans2",
            max_new_tokens=64,
            runtime_loader=lambda *args: (
                FakeTorch,
                tokenizer,
                model,
                FakeIndicProcessor(),
            ),
        )

        backend(
            text="a long natural sentence",
            source_language="urd_Arab",
            target_language="eng_Latn",
        )

        self.assertEqual(
            model.calls[0]["max_new_tokens"],
            translation_token_budget(180, minimum=64),
        )

    def test_indictrans2_keeps_minimum_for_short_speech(self):
        from interpreter.providers.model_backends import (
            LazyIndicTrans2Backend,
        )

        tokenizer = LongFakeTokenizer(5)
        model = FakeModel()
        backend = LazyIndicTrans2Backend(
            model_name="test-indictrans2",
            max_new_tokens=64,
            runtime_loader=lambda *args: (
                FakeTorch,
                tokenizer,
                model,
                FakeIndicProcessor(),
            ),
        )

        backend(
            text="short",
            source_language="urd_Arab",
            target_language="eng_Latn",
        )

        self.assertEqual(model.calls[0]["max_new_tokens"], 64)

    def test_nllb_grows_token_budget_for_long_speech(self):
        from interpreter.providers.model_backends import (
            LazyNLLBBackend,
            translation_token_budget,
        )

        tokenizer = LongFakeTokenizer(180)
        model = FakeModel()
        backend = LazyNLLBBackend(
            model_name="test-nllb",
            max_new_tokens=64,
            runtime_loader=lambda *args: (
                FakeTorch,
                tokenizer,
                model,
            ),
        )

        backend(
            text="a long natural sentence",
            source_language="urd_Arab",
            target_language="eng_Latn",
        )

        self.assertEqual(
            model.calls[0]["max_new_tokens"],
            translation_token_budget(180, minimum=64),
        )


class SpeechSegmentFilterTests(unittest.TestCase):
    def test_text_is_kept_when_whisper_reports_no_segments(self):
        from interpreter.providers.model_backends import (
            filter_speech_text,
        )

        self.assertEqual(
            filter_speech_text({"text": "My name is Shoaib"}),
            "My name is Shoaib",
        )

    def test_confident_segments_are_joined(self):
        from interpreter.providers.model_backends import (
            filter_speech_text,
        )

        result = {
            "text": "ignored",
            "segments": [
                {
                    "text": "My name is Shoaib",
                    "no_speech_prob": 0.01,
                    "avg_logprob": -0.2,
                    "compression_ratio": 1.1,
                },
                {
                    "text": " and I am the patient",
                    "no_speech_prob": 0.02,
                    "avg_logprob": -0.3,
                    "compression_ratio": 1.2,
                },
            ],
        }

        self.assertEqual(
            filter_speech_text(result),
            "My name is Shoaib and I am the patient",
        )

    def test_hallucinated_silence_segment_is_dropped(self):
        from interpreter.providers.model_backends import (
            filter_speech_text,
        )

        result = {
            "text": "Thank you.",
            "segments": [
                {
                    # Whisper's classic filler on near-silent audio.
                    "text": "Thank you.",
                    "no_speech_prob": 0.92,
                    "avg_logprob": -1.4,
                    "compression_ratio": 0.9,
                }
            ],
        }

        self.assertEqual(filter_speech_text(result), "")

    def test_repetition_loop_segment_is_dropped(self):
        from interpreter.providers.model_backends import (
            filter_speech_text,
        )

        result = {
            "segments": [
                {
                    "text": "ha ha ha ha ha ha ha ha",
                    "no_speech_prob": 0.05,
                    "avg_logprob": -0.4,
                    "compression_ratio": 3.6,
                }
            ],
        }

        self.assertEqual(filter_speech_text(result), "")

    def test_confident_segment_survives_beside_a_dropped_one(self):
        from interpreter.providers.model_backends import (
            filter_speech_text,
        )

        result = {
            "segments": [
                {
                    "text": "Thank you.",
                    "no_speech_prob": 0.95,
                    "avg_logprob": -1.5,
                    "compression_ratio": 0.9,
                },
                {
                    "text": "Where does it hurt",
                    "no_speech_prob": 0.02,
                    "avg_logprob": -0.25,
                    "compression_ratio": 1.1,
                },
            ],
        }

        self.assertEqual(
            filter_speech_text(result),
            "Where does it hurt",
        )

    def test_punctuation_only_output_is_dropped(self):
        from interpreter.providers.model_backends import (
            filter_speech_text,
        )

        result = {
            "segments": [
                {
                    "text": " ... ۔ ",
                    "no_speech_prob": 0.05,
                    "avg_logprob": -0.3,
                    "compression_ratio": 1.0,
                }
            ],
        }

        self.assertEqual(filter_speech_text(result), "")

    def test_low_confidence_alone_does_not_drop_speech(self):
        from interpreter.providers.model_backends import (
            filter_speech_text,
        )

        # Quiet but real speech: unsure, yet the model still hears voice.
        result = {
            "segments": [
                {
                    "text": "mujhe bukhar hai",
                    "no_speech_prob": 0.10,
                    "avg_logprob": -1.6,
                    "compression_ratio": 1.1,
                }
            ],
        }

        self.assertEqual(
            filter_speech_text(result),
            "mujhe bukhar hai",
        )


class WhisperJunkFilterTests(unittest.TestCase):
    def test_backend_drops_hallucinated_transcript(self):
        from interpreter.providers.model_backends import (
            LazyWhisperBackend,
        )

        class HallucinatingWhisper:
            def transcribe(self, audio, **kwargs):
                return {
                    "text": "Thank you.",
                    "language": "ur",
                    "segments": [
                        {
                            "text": "Thank you.",
                            "no_speech_prob": 0.96,
                            "avg_logprob": -1.5,
                            "compression_ratio": 0.8,
                        }
                    ],
                }

        backend = LazyWhisperBackend(
            model_name="test",
            model_loader=lambda *args: HallucinatingWhisper(),
        )

        speech = backend(
            pcm=b"\x00\x00" * 160,
            sample_rate=16000,
            channels=1,
            language="ur",
        )

        self.assertEqual(speech.text, "")
