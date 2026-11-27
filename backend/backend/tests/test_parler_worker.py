from __future__ import annotations

import base64
from contextlib import redirect_stdout
import io
import json
import unittest

from interpreter.providers.parler_worker import (
    build_parler_synthesizer,
    main,
    run_worker,
)


class ParlerWorkerTests(unittest.TestCase):
    def test_main_keeps_stdout_clean_for_json_protocol(self):
        requests = io.StringIO(
            json.dumps(
                {"text": "میرا نام شعیب ہے"},
                ensure_ascii=False,
            )
            + "\n"
        )
        protocol = io.StringIO()

        def builder(*, model_name, description, device="cpu", seed=0):
            print("MODEL LOAD NOISE")

            def synthesize(text):
                print("GENERATION NOISE")
                return b"RIFF-clean-protocol", 44100, 100

            return synthesize

        with redirect_stdout(protocol):
            main(
                [
                    "--model",
                    "ai4bharat/indic-parler-tts",
                    "--description",
                    "Natural Pakistani Urdu voice",
                ],
                input_stream=requests,
                output_stream=protocol,
                synthesizer_builder=builder,
            )

        lines = [
            line
            for line in protocol.getvalue().splitlines()
            if line.strip()
        ]

        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertEqual(
            base64.b64decode(payload["audio_b64"]),
            b"RIFF-clean-protocol",
        )

    def test_main_builds_synthesizer_and_runs_worker(self):
        requests = io.StringIO(
            json.dumps(
                {"text": "میرا نام شعیب ہے"},
                ensure_ascii=False,
            )
            + "\n"
        )
        responses = io.StringIO()
        builds = []
        calls = []

        def builder(*, model_name, description, device="cpu", seed=0):
            builds.append((model_name, description))

            def synthesize(text):
                calls.append(text)
                return b"RIFF-cli-wav", 44100, 100

            return synthesize

        main(
            [
                "--model",
                "ai4bharat/indic-parler-tts",
                "--description",
                "Natural Pakistani Urdu voice",
            ],
            input_stream=requests,
            output_stream=responses,
            synthesizer_builder=builder,
        )

        self.assertEqual(
            builds,
            [
                (
                    "ai4bharat/indic-parler-tts",
                    "Natural Pakistani Urdu voice",
                )
            ],
        )
        self.assertEqual(calls, ["میرا نام شعیب ہے"])

        payload = json.loads(responses.getvalue().strip())
        self.assertEqual(
            base64.b64decode(payload["audio_b64"]),
            b"RIFF-cli-wav",
        )

    def test_build_synthesizer_loads_model_once_and_generates_wav(self):
        loads = []
        calls = []

        class FakeTensor:
            def to(self, device):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self

            def squeeze(self):
                return [0.0, 0.1, -0.1]

        class FakeBatch:
            input_ids = FakeTensor()
            attention_mask = FakeTensor()

        class FakeTokenizer:
            def __call__(self, text, return_tensors=None):
                calls.append(("tokenize", text))
                return FakeBatch()

        class FakeConfig:
            sampling_rate = 44100

            class text_encoder:
                _name_or_path = "fake-description-tokenizer"

        class FakeModel:
            config = FakeConfig()

            def to(self, device):
                return self

            def generate(self, **kwargs):
                calls.append(("generate", kwargs))
                return FakeTensor()

        def model_loader(model_name):
            loads.append(("model", model_name))
            return FakeModel()

        def tokenizer_loader(name):
            loads.append(("tokenizer", name))
            return FakeTokenizer()

        def wav_encoder(audio, sample_rate):
            calls.append(("wav", audio, sample_rate))
            return b"RIFF-real-wav", 77

        synthesize = build_parler_synthesizer(
            model_name="ai4bharat/indic-parler-tts",
            description="Natural Pakistani Urdu voice",
            model_loader=model_loader,
            tokenizer_loader=tokenizer_loader,
            wav_encoder=wav_encoder,
        )

        first = synthesize("میرا نام شعیب ہے")
        second = synthesize("آپ کیسے ہیں")

        self.assertEqual(
            [item for item in loads if item[0] == "model"],
            [("model", "ai4bharat/indic-parler-tts")],
        )
        self.assertEqual(first, (b"RIFF-real-wav", 44100, 77))
        self.assertEqual(second, (b"RIFF-real-wav", 44100, 77))

    def test_build_synthesizer_exposes_streaming_capability(self):
        calls = []
        emitted = []

        class FakeTensor:
            def to(self, device):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self

            def squeeze(self):
                return [0.0, 0.1, -0.1]

        class FakeBatch:
            input_ids = FakeTensor()
            attention_mask = FakeTensor()

        class FakeTokenizer:
            def __call__(self, text, return_tensors=None):
                return FakeBatch()

        class FakeConfig:
            sampling_rate = 44100

            class text_encoder:
                _name_or_path = "fake-description-tokenizer"

        class FakeModel:
            config = FakeConfig()

            def to(self, device):
                return self

            def generate(self, **kwargs):
                calls.append(("generate", kwargs))
                return FakeTensor()

        class FakeStreamer:
            def __iter__(self):
                yield [0.0, 0.25]
                yield [-0.25, 0.5]

        def model_loader(model_name):
            return FakeModel()

        def tokenizer_loader(name):
            return FakeTokenizer()

        def streamer_factory(model, *, device, play_steps):
            calls.append(
                ("streamer", device, play_steps)
            )
            return FakeStreamer()

        def wav_encoder(audio, sample_rate):
            calls.append(("wav", audio, sample_rate))
            return b"RIFF-stream-final", 100

        synthesize = build_parler_synthesizer(
            model_name="ai4bharat/indic-parler-tts",
            description="Natural Urdu voice",
            device="cuda",
            model_loader=model_loader,
            tokenizer_loader=tokenizer_loader,
            wav_encoder=wav_encoder,
            streamer_factory=streamer_factory,
        )

        self.assertTrue(callable(synthesize.stream))

        result = synthesize.stream(
            "میرا نام شعیب ہے",
            lambda audio, sample_rate: emitted.append(
                (audio, sample_rate)
            ),
        )

        self.assertEqual(len(emitted), 2)
        self.assertTrue(all(item[0] for item in emitted))
        self.assertEqual(
            [item[1] for item in emitted],
            [44100, 44100],
        )
        self.assertEqual(
            result,
            (b"RIFF-stream-final", 44100, 100),
        )
        self.assertIn(
            ("streamer", "cuda", 10),
            calls,
        )
        self.assertIn(
            "streamer",
            calls[1][1],
        )

    def test_build_synthesizer_uses_configured_device(self):
        devices = []

        class FakeTensor:
            def to(self, device):
                devices.append(("tensor", device))
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self

            def squeeze(self):
                return [0.0, 0.1]

        class FakeBatch:
            input_ids = FakeTensor()
            attention_mask = FakeTensor()

        class FakeTokenizer:
            def __call__(self, text, return_tensors=None):
                return FakeBatch()

        class FakeConfig:
            sampling_rate = 44100

            class text_encoder:
                _name_or_path = "fake-description-tokenizer"

        class FakeModel:
            config = FakeConfig()

            def to(self, device):
                devices.append(("model", device))
                return self

            def generate(self, **kwargs):
                return FakeTensor()

        def model_loader(model_name):
            return FakeModel()

        def tokenizer_loader(name):
            return FakeTokenizer()

        def wav_encoder(audio, sample_rate):
            return b"RIFF-device-wav", 10

        synthesize = build_parler_synthesizer(
            model_name="ai4bharat/indic-parler-tts",
            description="Natural Urdu voice",
            device="cuda",
            model_loader=model_loader,
            tokenizer_loader=tokenizer_loader,
            wav_encoder=wav_encoder,
        )

        synthesize("میرا نام شعیب ہے")

        self.assertIn(("model", "cuda"), devices)
        self.assertNotIn(("tensor", "cpu"), devices)
        self.assertIn(("tensor", "cuda"), devices)

    def test_worker_reads_json_lines_and_returns_wav_response(self):
        requests = io.StringIO(
            json.dumps(
                {"text": "میرا نام شعیب ہے"},
                ensure_ascii=False,
            )
            + "\n"
        )
        responses = io.StringIO()
        calls = []

        def synthesize(text):
            calls.append(text)
            return b"RIFF-test-wav", 44100, 123

        run_worker(
            requests,
            responses,
            synthesize=synthesize,
        )

        self.assertEqual(
            calls,
            ["میرا نام شعیب ہے"],
        )

        payload = json.loads(
            responses.getvalue().strip()
        )

        self.assertEqual(
            base64.b64decode(payload["audio_b64"]),
            b"RIFF-test-wav",
        )
        self.assertEqual(payload["sample_rate"], 44100)
        self.assertEqual(payload["channels"], 1)
        self.assertEqual(payload["encoding"], "wav")
        self.assertEqual(payload["duration_ms"], 123)
    def test_worker_streams_chunks_before_final_wav_response(self):
        requests = io.StringIO(
            json.dumps(
                {
                    "text": "میرا نام شعیب ہے",
                    "stream": True,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        responses = io.StringIO()

        def synthesize(text):
            raise AssertionError(
                "non-streaming synthesizer should not be used"
            )

        def stream_synthesize(text, emit_chunk):
            self.assertEqual(text, "میرا نام شعیب ہے")
            emit_chunk(b"pcm-one", 44100)
            emit_chunk(b"pcm-two", 44100)
            return b"RIFF-final-wav", 44100, 200

        run_worker(
            requests,
            responses,
            synthesize=synthesize,
            stream_synthesize=stream_synthesize,
        )

        payloads = [
            json.loads(line)
            for line in responses.getvalue().splitlines()
            if line.strip()
        ]

        self.assertEqual(len(payloads), 3)

        self.assertEqual(payloads[0]["type"], "chunk")
        self.assertEqual(payloads[0]["chunk_index"], 0)
        self.assertFalse(payloads[0]["is_final"])
        self.assertEqual(payloads[0]["encoding"], "pcm_s16le")
        self.assertEqual(
            base64.b64decode(payloads[0]["audio_b64"]),
            b"pcm-one",
        )

        self.assertEqual(payloads[1]["type"], "chunk")
        self.assertEqual(payloads[1]["chunk_index"], 1)
        self.assertFalse(payloads[1]["is_final"])
        self.assertEqual(
            base64.b64decode(payloads[1]["audio_b64"]),
            b"pcm-two",
        )

        self.assertEqual(payloads[2]["type"], "done")
        self.assertTrue(payloads[2]["is_final"])
        self.assertEqual(payloads[2]["encoding"], "wav")
        self.assertEqual(
            base64.b64decode(payloads[2]["audio_b64"]),
            b"RIFF-final-wav",
        )

    def test_main_uses_streaming_capability_from_synthesizer(self):
        requests = io.StringIO(
            json.dumps(
                {
                    "text": "میرا نام شعیب ہے",
                    "stream": True,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        responses = io.StringIO()

        def builder(*, model_name, description, device="cpu", seed=0):
            def synthesize(text):
                return b"RIFF-fallback", 44100, 100

            def stream(text, emit_chunk):
                emit_chunk(b"pcm-stream", 44100)
                return b"RIFF-stream-final", 44100, 120

            synthesize.stream = stream
            return synthesize

        main(
            [
                "--model",
                "ai4bharat/indic-parler-tts",
                "--description",
                "Natural Urdu voice",
            ],
            input_stream=requests,
            output_stream=responses,
            synthesizer_builder=builder,
        )

        payloads = [
            json.loads(line)
            for line in responses.getvalue().splitlines()
            if line.strip()
        ]

        self.assertEqual(payloads[0]["type"], "chunk")
        self.assertEqual(
            base64.b64decode(payloads[0]["audio_b64"]),
            b"pcm-stream",
        )
        self.assertEqual(payloads[1]["type"], "done")
        self.assertEqual(
            base64.b64decode(payloads[1]["audio_b64"]),
            b"RIFF-stream-final",
        )

    def test_main_forwards_device_to_synthesizer_builder(self):
        requests = io.StringIO(
            json.dumps({"text": "میرا نام شعیب ہے"}, ensure_ascii=False)
            + "\n"
        )
        responses = io.StringIO()
        builds = []

        def builder(*, model_name, description, device, seed=0):
            builds.append((model_name, description, device))

            def synthesize(text):
                return b"RIFF-device-test", 44100, 100

            return synthesize

        main(
            [
                "--model",
                "ai4bharat/indic-parler-tts",
                "--description",
                "Natural Urdu voice",
                "--device",
                "cuda",
            ],
            input_stream=requests,
            output_stream=responses,
            synthesizer_builder=builder,
        )

        self.assertEqual(
            builds,
            [
                (
                    "ai4bharat/indic-parler-tts",
                    "Natural Urdu voice",
                    "cuda",
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
