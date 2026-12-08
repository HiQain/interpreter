from __future__ import annotations

import base64
import json
import subprocess
import io
import math
import queue
import threading
import wave
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

from .request_aware import BackendAudio, BackendSpeech


class ModelDependencyError(RuntimeError):
    pass


class ModelInferenceError(RuntimeError):
    pass


def normalize_parler_text(text: str) -> str:
    text = str(text or "").strip()

    if text.endswith("۔"):
        text = text[:-1].rstrip()

    if not text:
        raise ModelInferenceError("Parler text cannot be empty")

    return text


class LazyResource:
    def __init__(
        self,
        factory: Callable,
        *,
        resource_name: str,
    ):
        self.factory = factory
        self.resource_name = resource_name
        self._value = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._value is not None

    def get(self):
        if self._value is not None:
            return self._value

        with self._lock:
            if self._value is None:
                value = self.factory()
                if value is None:
                    raise ModelDependencyError(
                        f"{self.resource_name} loader returned None"
                    )
                self._value = value

        return self._value

    def close(self):
        with self._lock:
            value = self._value
            self._value = None

        close = getattr(value, "close", None)
        if callable(close):
            close()


def _default_whisper_loader(
    model_name: str,
    device: str,
    download_root: str | None,
):
    try:
        import whisper
    except ImportError as error:
        raise ModelDependencyError(
            "Local Whisper requires openai-whisper"
        ) from error

    kwargs = {"device": device}
    if download_root:
        kwargs["download_root"] = download_root

    return whisper.load_model(
        model_name,
        **kwargs,
    )


def _pcm_to_whisper_audio(
    pcm: bytes,
    sample_rate: int,
    channels: int,
):
    try:
        import numpy as np
        from scipy.signal import resample_poly
    except ImportError as error:
        raise ModelDependencyError(
            "Local audio conversion requires numpy and scipy"
        ) from error

    if not pcm:
        raise ModelInferenceError("PCM audio cannot be empty")
    if len(pcm) % 2:
        pcm = pcm[:-1]
    if not pcm:
        raise ModelInferenceError(
            "PCM audio has no complete samples"
        )

    samples = np.frombuffer(pcm, dtype="<i2")

    if channels > 1:
        complete = (
            samples.size // channels
        ) * channels
        samples = samples[:complete]
        if samples.size == 0:
            raise ModelInferenceError(
                "PCM audio has no complete channel frame"
            )
        samples = samples.reshape(-1, channels).mean(axis=1)

    audio = samples.astype(np.float32) / 32768.0

    if sample_rate != 16000:
        divisor = math.gcd(sample_rate, 16000)
        audio = resample_poly(
            audio,
            16000 // divisor,
            sample_rate // divisor,
        ).astype(np.float32)

    return audio


def _default_faster_whisper_loader(
    model_name: str,
    device: str,
    download_root: str | None,
    compute_type: str,
):
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise ModelDependencyError(
            "Local faster-whisper requires faster-whisper"
        ) from error

    kwargs = {
        "device": device,
        "compute_type": compute_type,
    }
    if download_root:
        kwargs["download_root"] = download_root

    return WhisperModel(model_name, **kwargs)


class LazyFasterWhisperBackend:
    """CTranslate2 runtime for the same Whisper weights.

    The decode options match LazyWhisperBackend so a deployment can
    switch engines without changing what the model is asked to do. The
    segment stream is collected into the mapping filter_speech_text
    expects, so the hallucination filtering that openai-whisper output
    goes through applies here unchanged.
    """

    def __init__(
        self,
        *,
        model_name: str = "large-v3",
        device: str = "cpu",
        download_root: str | None = None,
        compute_type: str = "float16",
        model_loader: Callable | None = None,
        audio_converter: Callable = _pcm_to_whisper_audio,
    ):
        if not str(model_name).strip():
            raise ValueError("model_name cannot be empty")
        if not str(compute_type).strip():
            raise ValueError("compute_type cannot be empty")

        self.model_name = model_name
        self.device = device
        self.download_root = download_root
        self.compute_type = compute_type
        self.audio_converter = audio_converter
        loader = model_loader or _default_faster_whisper_loader

        self.resource = LazyResource(
            lambda: loader(
                model_name,
                device,
                download_root,
                compute_type,
            ),
            resource_name=(
                f"faster-whisper model {model_name}"
            ),
        )
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.resource.loaded

    def __call__(
        self,
        *,
        pcm: bytes,
        sample_rate: int,
        channels: int,
        language: str,
        initial_prompt: str | None = None,
    ) -> BackendSpeech:
        audio = self.audio_converter(
            pcm,
            sample_rate,
            channels,
        )
        model = self.resource.get()

        transcribe_options = {
            "language": language,
            "task": "transcribe",
            "temperature": 0.0,
            "beam_size": 1,
            "condition_on_previous_text": False,
            "compression_ratio_threshold": 2.2,
            "log_prob_threshold": -1.2,
            "no_speech_threshold": 0.55,
            # Segmentation already decided where speech starts and
            # ends, so a second voice gate here would only clip it.
            "vad_filter": False,
        }
        if initial_prompt:
            transcribe_options["initial_prompt"] = initial_prompt

        with self._inference_lock:
            segments, info = model.transcribe(
                audio,
                **transcribe_options,
            )
            # transcribe returns a generator, so the inference has not
            # actually run until it is consumed. Draining it inside the
            # lock keeps one utterance per model at a time.
            collected = [
                {
                    "text": str(
                        getattr(segment, "text", "") or ""
                    ),
                    "no_speech_prob": float(
                        getattr(segment, "no_speech_prob", 0.0)
                        or 0.0
                    ),
                    "avg_logprob": float(
                        getattr(segment, "avg_logprob", 0.0)
                        or 0.0
                    ),
                    "compression_ratio": float(
                        getattr(
                            segment, "compression_ratio", 0.0
                        )
                        or 0.0
                    ),
                }
                for segment in segments
            ]

        result = {
            "text": "".join(
                segment["text"] for segment in collected
            ),
            "segments": collected,
        }

        text = filter_speech_text(result)
        detected = str(
            getattr(info, "language", None) or language
        )

        return BackendSpeech(
            text=text,
            detected_language=detected,
        )


class LazyWhisperBackend:
    def __init__(
        self,
        *,
        model_name: str = "large-v3",
        device: str = "cpu",
        download_root: str | None = None,
        model_loader: Callable | None = None,
        audio_converter: Callable = _pcm_to_whisper_audio,
    ):
        self.model_name = model_name
        self.device = device
        self.download_root = download_root
        self.audio_converter = audio_converter
        loader = model_loader or _default_whisper_loader

        self.resource = LazyResource(
            lambda: loader(
                model_name,
                device,
                download_root,
            ),
            resource_name=f"Whisper model {model_name}",
        )
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.resource.loaded

    def __call__(
        self,
        *,
        pcm: bytes,
        sample_rate: int,
        channels: int,
        language: str,
        initial_prompt: str | None = None,
    ) -> BackendSpeech:
        audio = self.audio_converter(
            pcm,
            sample_rate,
            channels,
        )
        model = self.resource.get()

        transcribe_options = {
            "language": language,
            "task": "transcribe",
            "fp16": self.device.startswith("cuda"),
            "temperature": 0.0,
            "beam_size": 1,
            "condition_on_previous_text": False,
            "compression_ratio_threshold": 2.2,
            "logprob_threshold": -1.2,
            "no_speech_threshold": 0.55,
        }
        if initial_prompt:
            transcribe_options["initial_prompt"] = initial_prompt

        with self._inference_lock:
            result = model.transcribe(
                audio,
                **transcribe_options,
            )

        if not isinstance(result, dict):
            raise ModelInferenceError(
                "Whisper response must be an object"
            )

        text = filter_speech_text(result)
        detected = str(
            result.get("language") or language
        )

        return BackendSpeech(
            text=text,
            detected_language=detected,
        )


# Whisper invents filler ("Thank you.", "شکریہ") when handed near-silent or
# very short audio, and loops on noise. It reports its own doubt per
# segment, so the junk is filtered on those signals rather than on a guess
# about the audio.
DEFAULT_NO_SPEECH_PROBABILITY = 0.75
DEFAULT_SEGMENT_LOGPROB_THRESHOLD = -1.0
DEFAULT_COMPRESSION_RATIO_THRESHOLD = 2.4

# Punctuation, quotation and ellipsis characters across both scripts.
_PUNCTUATION_ONLY = set(
    " \t\r\n.,!?;:-–—_'\"“”‘’()[]{}…،۔؟؛«»"
)


def _is_punctuation_only(text: str) -> bool:
    return not set(text) - _PUNCTUATION_ONLY


def filter_speech_text(
    result: dict,
    *,
    no_speech_probability: float = DEFAULT_NO_SPEECH_PROBABILITY,
    logprob_threshold: float = DEFAULT_SEGMENT_LOGPROB_THRESHOLD,
    compression_ratio_threshold: float = (
        DEFAULT_COMPRESSION_RATIO_THRESHOLD
    ),
) -> str:
    """Drop segments Whisper itself flags as not-speech or looping."""
    segments = result.get("segments")

    if not isinstance(segments, list) or not segments:
        text = str(result.get("text") or "").strip()
        return "" if _is_punctuation_only(text) else text

    kept = []

    for segment in segments:
        if not isinstance(segment, dict):
            continue

        text = str(segment.get("text") or "").strip()
        if not text or _is_punctuation_only(text):
            continue

        no_speech = float(segment.get("no_speech_prob") or 0.0)
        avg_logprob = float(segment.get("avg_logprob") or 0.0)
        compression = float(
            segment.get("compression_ratio") or 0.0
        )

        # Repetition loops are junk regardless of confidence.
        if compression >= compression_ratio_threshold:
            continue

        # Only reject when the model both hears no voice AND is unsure.
        # Quiet real speech is unsure but still registers as voice.
        if (
            no_speech >= no_speech_probability
            and avg_logprob <= logprob_threshold
        ):
            continue

        kept.append(text)

    return " ".join(kept).strip()


# A fixed 64-token ceiling silently truncated any sentence longer than a
# short phrase, which is why clipped, robotic speech translated cleanly
# while natural full sentences came back cut off mid-thought.
DEFAULT_TRANSLATION_LENGTH_RATIO = 2.0
DEFAULT_TRANSLATION_LENGTH_MARGIN = 16
DEFAULT_TRANSLATION_TOKEN_CAP = 512


def translation_token_budget(
    input_tokens: int,
    *,
    minimum: int,
    ratio: float = DEFAULT_TRANSLATION_LENGTH_RATIO,
    margin: int = DEFAULT_TRANSLATION_LENGTH_MARGIN,
    cap: int = DEFAULT_TRANSLATION_TOKEN_CAP,
) -> int:
    """Output budget that grows with the input, so long turns survive."""
    if input_tokens <= 0:
        return minimum

    scaled = int(input_tokens * ratio) + margin
    return max(minimum, min(cap, scaled))


def _input_token_count(inputs) -> int:
    """Token length of a tokenizer batch, tensor or plain list alike."""
    try:
        ids = inputs["input_ids"]
    except (TypeError, KeyError, IndexError):
        return 0

    shape = getattr(ids, "shape", None)
    if shape is not None:
        try:
            return int(shape[-1])
        except (TypeError, IndexError):
            return 0

    try:
        first = ids[0]
    except (TypeError, IndexError):
        return 0

    if isinstance(first, (list, tuple)):
        return len(first)

    try:
        return len(ids)
    except TypeError:
        return 0


def _default_nllb_loader(
    model_name: str,
    device: str,
):
    try:
        import torch
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )
    except ImportError as error:
        raise ModelDependencyError(
            "Local NLLB requires torch and transformers"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )
    model.to(device)
    model.eval()

    return torch, tokenizer, model


class LazyNLLBBackend:
    def __init__(
        self,
        *,
        model_name: str = (
            "facebook/nllb-200-distilled-600M"
        ),
        device: str = "cpu",
        max_new_tokens: int = 64,
        num_beams: int = 1,
        runtime_loader: Callable | None = None,
    ):
        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be positive"
            )
        if num_beams <= 0:
            raise ValueError(
                "num_beams must be positive"
            )

        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        loader = runtime_loader or _default_nllb_loader

        self.resource = LazyResource(
            lambda: loader(model_name, device),
            resource_name=f"NLLB model {model_name}",
        )
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.resource.loaded

    def __call__(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
    ) -> str:
        text = str(text or "").strip()
        if not text:
            return ""

        torch, tokenizer, model = self.resource.get()

        with self._inference_lock:
            tokenizer.src_lang = source_language
            target_id = tokenizer.convert_tokens_to_ids(
                target_language
            )
            if target_id is None or target_id < 0:
                raise ModelInferenceError(
                    "NLLB target language token is unavailable: "
                    f"{target_language}"
                )

            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)

            inference_context = getattr(
                torch,
                "inference_mode",
                nullcontext,
            )

            with inference_context():
                generated = model.generate(
                    **inputs,
                    forced_bos_token_id=target_id,
                    max_new_tokens=translation_token_budget(
                        _input_token_count(inputs),
                        minimum=self.max_new_tokens,
                    ),
                    num_beams=self.num_beams,
                    do_sample=False,
                )

            translated = tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
            )

        if not translated:
            return ""
        return str(translated[0]).strip()


def _default_indictrans2_loader(
    model_name: str,
    device: str,
):
    try:
        import torch
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )
        from IndicTransToolkit.processor import (
            IndicProcessor,
        )
    except ImportError as error:
        raise ModelDependencyError(
            "Local IndicTrans2 requires torch, "
            "transformers, and IndicTransToolkit"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()

    processor = IndicProcessor(inference=True)

    return torch, tokenizer, model, processor


class LazyIndicTrans2Backend:
    def __init__(
        self,
        *,
        model_name: str,
        device: str = "cpu",
        max_new_tokens: int = 64,
        num_beams: int = 1,
        runtime_loader: Callable | None = None,
    ):
        if not str(model_name).strip():
            raise ValueError(
                "model_name cannot be empty"
            )
        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be positive"
            )
        if num_beams <= 0:
            raise ValueError(
                "num_beams must be positive"
            )

        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

        loader = (
            runtime_loader
            or _default_indictrans2_loader
        )

        self.resource = LazyResource(
            lambda: loader(model_name, device),
            resource_name=(
                f"IndicTrans2 model {model_name}"
            ),
        )
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.resource.loaded

    def __call__(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
    ) -> str:
        text = str(text or "").strip()
        if not text:
            return ""

        (
            torch,
            tokenizer,
            model,
            processor,
        ) = self.resource.get()

        with self._inference_lock:
            batch = processor.preprocess_batch(
                [text],
                src_lang=source_language,
                tgt_lang=target_language,
            )

            inputs = tokenizer(
                batch,
                truncation=True,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)

            inference_context = getattr(
                torch,
                "inference_mode",
                None,
            )
            if inference_context is None:
                inference_context = getattr(
                    torch,
                    "no_grad",
                    nullcontext,
                )

            with inference_context():
                generated = model.generate(
                    **inputs,
                    use_cache=True,
                    min_length=0,
                    max_new_tokens=translation_token_budget(
                        _input_token_count(inputs),
                        minimum=self.max_new_tokens,
                    ),
                    num_beams=self.num_beams,
                    num_return_sequences=1,
                    do_sample=False,
                )

            decoded = tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            translations = processor.postprocess_batch(
                decoded,
                lang=target_language,
            )

        if not translations:
            return ""

        return str(translations[0]).strip()


def _default_translategemma_loader(
    model_name: str,
    device: str,
):
    try:
        import torch
        import transformers
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
        )
    except ImportError as error:
        raise ModelDependencyError(
            "Local TranslateGemma requires torch and a transformers "
            "release with Gemma 3 support"
        ) from error

    # bfloat16 halves the memory of float32 with none of float16's
    # overflow risk; CPU stays float32 because bfloat16 matmuls there
    # are slow.
    dtype = (
        torch.bfloat16
        if str(device).startswith("cuda")
        else torch.float32
    )

    # transformers renamed torch_dtype to dtype; passing the old name
    # to a release that only knows the new one is silently ignored and
    # loads float32, which doubles memory and latency.
    major, minor = (
        int(part)
        for part in transformers.__version__.split(".")[:2]
    )
    dtype_argument = (
        "dtype"
        if (major, minor) >= (4, 56)
        else "torch_dtype"
    )

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        **{dtype_argument: dtype},
    )
    model.to(device)
    model.eval()

    return torch, processor, model


class LazyTranslateGemmaBackend:
    """Google's TranslateGemma, a Gemma 3 model tuned only to translate.

    It is a decoder-only language model rather than an encoder-decoder
    like NLLB, so the request goes through the model's own chat template,
    which carries the language pair as structured fields instead of as
    a prompt the model could misread.
    """

    def __init__(
        self,
        *,
        model_name: str,
        device: str = "cpu",
        max_new_tokens: int = 64,
        num_beams: int = 1,
        runtime_loader: Callable | None = None,
    ):
        if not str(model_name).strip():
            raise ValueError(
                "model_name cannot be empty"
            )
        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be positive"
            )
        if num_beams <= 0:
            raise ValueError(
                "num_beams must be positive"
            )

        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

        loader = (
            runtime_loader
            or _default_translategemma_loader
        )

        self.resource = LazyResource(
            lambda: loader(model_name, device),
            resource_name=(
                f"TranslateGemma model {model_name}"
            ),
        )
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.resource.loaded

    def __call__(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
    ) -> str:
        text = str(text or "").strip()
        if not text:
            return ""

        torch, processor, model = self.resource.get()

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": source_language,
                        "target_lang_code": target_language,
                        "text": text,
                    }
                ],
            }
        ]

        with self._inference_lock:
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)

            prompt_length = _input_token_count(inputs)

            # The budget follows the text being translated, not the
            # chat template wrapped around it, or every short turn
            # would be allowed a long answer.
            text_tokens = _input_token_count(
                processor.tokenizer(text)
            )

            inference_context = getattr(
                torch,
                "inference_mode",
                nullcontext,
            )

            with inference_context():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=translation_token_budget(
                        text_tokens,
                        minimum=self.max_new_tokens,
                    ),
                    num_beams=self.num_beams,
                    do_sample=False,
                )

            decoded = processor.decode(
                generated[0][prompt_length:],
                skip_special_tokens=True,
            )

        translated = str(decoded or "").strip()

        # An empty answer to non-empty speech is a failure, not a
        # translation. Raising lets the router hand the turn to the
        # fallback model instead of silently dropping what was said.
        if not translated:
            raise ModelInferenceError(
                "TranslateGemma returned an empty translation"
            )

        return translated


def _default_piper_loader(
    model_path: str,
    config_path: str | None,
    use_cuda: bool,
):
    try:
        from piper.voice import PiperVoice
    except ImportError as error:
        raise ModelDependencyError(
            "Local Piper requires piper-tts"
        ) from error

    return PiperVoice.load(
        model_path,
        config_path=config_path,
        use_cuda=use_cuda,
    )


def _default_synthesis_config(
    length_scale: float,
    volume: float,
):
    try:
        from piper.config import SynthesisConfig
    except ImportError as error:
        raise ModelDependencyError(
            "Local Piper requires piper-tts"
        ) from error

    return SynthesisConfig(
        length_scale=length_scale,
        volume=volume,
    )


def _default_parler_process_factory(command):
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )


class ParlerSubprocessSynthesizer:
    def __init__(
        self,
        *,
        python_executable: str,
        model_name: str,
        description: str = "",
        device: str = "cpu",
        seed: int = 0,
        response_timeout_seconds: float = 30.0,
        process_factory: Callable | None = None,
    ):
        if not python_executable.strip():
            raise ValueError(
                "Parler python_executable cannot be empty"
            )
        if not model_name.strip():
            raise ValueError(
                "Parler model_name cannot be empty"
            )
        if response_timeout_seconds <= 0:
            raise ValueError(
                "Parler response_timeout_seconds must be positive"
            )

        self.python_executable = python_executable
        self.model_name = model_name
        self.description = description
        self.device = device
        self.seed = seed
        self.response_timeout_seconds = float(
            response_timeout_seconds
        )
        self.process_factory = (
            process_factory
            or _default_parler_process_factory
        )
        self.process = None
        self._response_queue = None
        self._reader_thread = None
        self._lock = threading.Lock()

    def _read_worker_output(self, process, responses):
        while True:
            try:
                line = process.stdout.readline()
            except BaseException as error:
                responses.put(("error", error))
                return

            responses.put(("line", line))
            if not line:
                return

    def _start_reader(self, process):
        # One item applies backpressure to a worker that emits output
        # faster than the request consumes it, and prevents unbounded
        # memory growth if a faulty worker floods stdout.
        responses = queue.Queue(maxsize=1)
        reader = threading.Thread(
            target=self._read_worker_output,
            args=(process, responses),
            name="meduno-parler-output",
            daemon=True,
        )
        self._response_queue = responses
        self._reader_thread = reader
        reader.start()

    @staticmethod
    def _stop_process(process):
        stdin = getattr(process, "stdin", None)
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass

        try:
            running = process.poll() is None
        except Exception:
            running = True

        if not running:
            return

        terminate = getattr(process, "terminate", None)
        if callable(terminate):
            try:
                terminate()
            except Exception:
                pass

        wait = getattr(process, "wait", None)
        if not callable(wait):
            return

        try:
            wait(timeout=1.0)
            return
        except (subprocess.TimeoutExpired, TimeoutError):
            pass
        except Exception:
            return

        kill = getattr(process, "kill", None)
        if callable(kill):
            try:
                kill()
            except Exception:
                return

        try:
            wait(timeout=1.0)
        except Exception:
            pass

    def _discard_process(self, process):
        if self.process is process:
            self.process = None
            self._response_queue = None
            self._reader_thread = None
        self._stop_process(process)

    def close(self):
        with self._lock:
            process = self.process
            if process is not None:
                self._discard_process(process)

    def _readline(self, process) -> str:
        responses = self._response_queue
        if responses is None:
            self._discard_process(process)
            raise ModelInferenceError(
                "Parler subprocess output reader is unavailable"
            )

        try:
            kind, value = responses.get(
                timeout=self.response_timeout_seconds
            )
        except queue.Empty as error:
            self._discard_process(process)
            raise ModelInferenceError(
                "Parler subprocess timed out after "
                f"{self.response_timeout_seconds:g} seconds"
            ) from error

        if kind == "error":
            self._discard_process(process)
            raise ModelInferenceError(
                "Parler subprocess output reader failed"
            ) from value

        if not value:
            self._discard_process(process)
            raise ModelInferenceError(
                "Parler subprocess returned no response"
            )

        return value

    def _start(self):
        if (
            self.process is not None
            and self.process.poll() is None
        ):
            return self.process

        worker_path = (
            Path(__file__)
            .with_name("parler_worker.py")
            .resolve()
        )

        command = [
            self.python_executable,
            "-u",
            str(worker_path),
            "--model",
            self.model_name,
            "--description",
            self.description,
            "--device",
            self.device,
            "--seed",
            str(self.seed),
        ]

        self.process = self.process_factory(command)

        if (
            self.process.stdin is None
            or self.process.stdout is None
        ):
            raise ModelDependencyError(
                "Parler subprocess requires stdin/stdout pipes"
            )

        self._start_reader(self.process)

        return self.process

    def __call__(self, text: str) -> BackendAudio:
        with self._lock:
            process = self._start()

            request = json.dumps(
                {"text": text},
                ensure_ascii=False,
            )
            process.stdin.write(request + "\n")
            process.stdin.flush()

            response_line = self._readline(process)

            try:
                response = json.loads(response_line)
            except json.JSONDecodeError as error:
                raise ModelInferenceError(
                    "Parler subprocess returned invalid JSON"
                ) from error

            if response.get("error"):
                raise ModelInferenceError(
                    f"Parler subprocess failed: "
                    f"{response['error']}"
                )

            try:
                audio = base64.b64decode(
                    response["audio_b64"]
                )
                sample_rate = int(
                    response["sample_rate"]
                )
            except (
                KeyError,
                TypeError,
                ValueError,
            ) as error:
                raise ModelInferenceError(
                    "Parler subprocess response is incomplete"
                ) from error

            if not audio:
                raise ModelInferenceError(
                    "Parler subprocess produced empty audio"
                )

            return BackendAudio(
                audio=audio,
                sample_rate=sample_rate,
                channels=int(
                    response.get("channels", 1)
                ),
                encoding=str(
                    response.get("encoding", "wav")
                ),
                duration_ms=int(
                    response.get("duration_ms", 0)
                ),
            )

    def stream(
        self,
        text: str,
        emit_chunk: Callable,
    ) -> BackendAudio:
        with self._lock:
            process = self._start()

            request = json.dumps(
                {
                    "text": text,
                    "stream": True,
                },
                ensure_ascii=False,
            )
            process.stdin.write(request + "\n")
            process.stdin.flush()

            while True:
                response_line = self._readline(process)

                try:
                    response = json.loads(response_line)
                except json.JSONDecodeError as error:
                    raise ModelInferenceError(
                        "Parler subprocess returned invalid JSON"
                    ) from error

                if response.get("error"):
                    raise ModelInferenceError(
                        f"Parler subprocess failed: "
                        f"{response['error']}"
                    )

                response_type = response.get("type")

                if response_type == "chunk":
                    try:
                        audio = base64.b64decode(
                            response["audio_b64"]
                        )
                        sample_rate = int(
                            response["sample_rate"]
                        )
                        chunk_index = int(
                            response["chunk_index"]
                        )
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                    ) as error:
                        raise ModelInferenceError(
                            "Parler subprocess chunk is incomplete"
                        ) from error

                    if not audio:
                        raise ModelInferenceError(
                            "Parler subprocess produced empty chunk"
                        )

                    emit_chunk(
                        BackendAudio(
                            audio=audio,
                            sample_rate=sample_rate,
                            channels=int(
                                response.get("channels", 1)
                            ),
                            encoding=str(
                                response.get(
                                    "encoding",
                                    "pcm_s16le",
                                )
                            ),
                            duration_ms=int(
                                response.get("duration_ms", 0)
                            ),
                        ),
                        chunk_index,
                    )
                    continue

                if response_type == "done":
                    try:
                        audio = base64.b64decode(
                            response["audio_b64"]
                        )
                        sample_rate = int(
                            response["sample_rate"]
                        )
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                    ) as error:
                        raise ModelInferenceError(
                            "Parler subprocess final response "
                            "is incomplete"
                        ) from error

                    if not audio:
                        raise ModelInferenceError(
                            "Parler subprocess produced empty "
                            "final audio"
                        )

                    return BackendAudio(
                        audio=audio,
                        sample_rate=sample_rate,
                        channels=int(
                            response.get("channels", 1)
                        ),
                        encoding=str(
                            response.get("encoding", "wav")
                        ),
                        duration_ms=int(
                            response.get("duration_ms", 0)
                        ),
                    )

                raise ModelInferenceError(
                    "Parler subprocess returned unexpected "
                    "stream response"
                )


class LazyParlerVoiceBackend:
    def __init__(
        self,
        *,
        model_name: str,
        synthesizer_loader: Callable,
    ):
        if not model_name.strip():
            raise ValueError(
                "Parler model_name cannot be empty"
            )

        self.model_name = model_name
        self.synthesizer = LazyResource(
            lambda: synthesizer_loader(model_name),
            resource_name=f"Parler voice {model_name}",
        )
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.synthesizer.loaded

    def __call__(self, text: str) -> BackendAudio:
        text = normalize_parler_text(text)
        synthesizer = self.synthesizer.get()

        with self._inference_lock:
            output = synthesizer(text)

        if not isinstance(output, BackendAudio):
            raise ModelInferenceError(
                "Parler synthesizer must return BackendAudio"
            )
        if not output.audio:
            raise ModelInferenceError(
                "Parler produced empty audio"
            )

        return output

    def stream(
        self,
        text: str,
        emit_chunk: Callable,
    ) -> BackendAudio:
        text = normalize_parler_text(text)
        synthesizer = self.synthesizer.get()
        stream_synthesize = getattr(
            synthesizer,
            "stream",
            None,
        )

        if not callable(stream_synthesize):
            raise ModelInferenceError(
                "Parler synthesizer does not support streaming"
            )

        with self._inference_lock:
            output = stream_synthesize(
                text,
                emit_chunk,
            )

        if not isinstance(output, BackendAudio):
            raise ModelInferenceError(
                "Parler synthesizer must return BackendAudio"
            )

        if not output.audio:
            raise ModelInferenceError(
                "Parler produced empty audio"
            )

        return output

    def close(self):
        with self._inference_lock:
            self.synthesizer.close()


class LazyPiperVoiceBackend:
    def __init__(
        self,
        *,
        model_path: str,
        config_path: str | None = None,
        use_cuda: bool = False,
        length_scale: float = 1.25,
        volume: float = 1.0,
        voice_loader: Callable | None = None,
        synthesis_config_factory: Callable | None = None,
    ):
        if not model_path.strip():
            raise ValueError(
                "Piper model_path cannot be empty"
            )
        if length_scale <= 0:
            raise ValueError(
                "length_scale must be positive"
            )
        if volume <= 0:
            raise ValueError("volume must be positive")

        self.model_path = model_path
        self.config_path = config_path
        self.use_cuda = use_cuda
        self.length_scale = length_scale
        self.volume = volume

        loader = voice_loader or _default_piper_loader
        config_factory = (
            synthesis_config_factory
            or _default_synthesis_config
        )

        self.voice = LazyResource(
            lambda: loader(
                model_path,
                config_path,
                use_cuda,
            ),
            resource_name=f"Piper voice {model_path}",
        )
        self.synthesis_config = LazyResource(
            lambda: config_factory(
                length_scale,
                volume,
            ),
            resource_name="Piper synthesis configuration",
        )
        self._inference_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.voice.loaded

    def __call__(self, text: str) -> BackendAudio:
        text = str(text or "").strip()
        if not text:
            raise ModelInferenceError(
                "Piper text cannot be empty"
            )

        voice = self.voice.get()
        synthesis_config = self.synthesis_config.get()
        buffer = io.BytesIO()

        with self._inference_lock:
            with wave.open(buffer, "wb") as output:
                voice.synthesize_wav(
                    text,
                    output,
                    syn_config=synthesis_config,
                )

        wav_bytes = buffer.getvalue()
        if (
            len(wav_bytes) <= 44
            or wav_bytes[:4] != b"RIFF"
        ):
            raise ModelInferenceError(
                "Piper produced invalid WAV audio"
            )

        with wave.open(
            io.BytesIO(wav_bytes),
            "rb",
        ) as audio:
            sample_rate = audio.getframerate()
            channels = audio.getnchannels()
            frames = audio.getnframes()
            duration_ms = int(
                frames * 1000 / sample_rate
            )

        return BackendAudio(
            audio=wav_bytes,
            sample_rate=sample_rate,
            channels=channels,
            encoding="wav",
            duration_ms=duration_ms,
        )


    def stream(self, text: str, emit_chunk) -> BackendAudio:
        import numpy as np

        text = str(text or "").strip()
        if not text:
            raise ModelInferenceError("Piper text cannot be empty")
        if not callable(emit_chunk):
            raise TypeError("emit_chunk must be callable")

        voice = self.voice.get()
        synthesis_config = self.synthesis_config.get()
        buffer = io.BytesIO()
        audio_format = None
        total_frames = 0
        chunk_index = 0

        with self._inference_lock:
            output = None
            try:
                for chunk in voice.synthesize(
                    text, syn_config=synthesis_config,
                ):
                    sample_rate = chunk.sample_rate
                    channels = chunk.sample_channels
                    if (
                        isinstance(sample_rate, bool)
                        or not isinstance(sample_rate, int)
                        or sample_rate <= 0
                        or isinstance(channels, bool)
                        or not isinstance(channels, int)
                        or channels <= 0
                        or chunk.sample_width != 2
                    ):
                        raise ModelInferenceError("Invalid Piper PCM format")

                    current_format = (sample_rate, channels)
                    if audio_format is not None and current_format != audio_format:
                        raise ModelInferenceError("Piper stream changed audio format")

                    samples = np.asarray(chunk.audio_int16_array)
                    if samples.dtype.kind != "i" or samples.dtype.itemsize != 2:
                        raise ModelInferenceError("Piper must provide signed PCM16")
                    pcm = samples.astype("<i2", copy=False).tobytes()
                    if len(pcm) % (2 * channels):
                        raise ModelInferenceError("Incomplete Piper PCM frame")
                    if not pcm:
                        continue

                    if output is None:
                        audio_format = current_format
                        output = wave.open(buffer, "wb")
                        output.setnchannels(channels)
                        output.setsampwidth(2)
                        output.setframerate(sample_rate)

                    frames = len(pcm) // (2 * channels)
                    output.writeframesraw(pcm)
                    total_frames += frames

                    emit_chunk(
                        BackendAudio(
                            audio=pcm,
                            sample_rate=sample_rate,
                            channels=channels,
                            encoding="pcm_s16le",
                            duration_ms=int(frames * 1000 / sample_rate),
                        ),
                        chunk_index,
                    )
                    chunk_index += 1
            finally:
                if output is not None:
                    output.close()

        if not total_frames or audio_format is None:
            raise ModelInferenceError("Piper produced no streaming audio")

        sample_rate, channels = audio_format
        return BackendAudio(
            audio=buffer.getvalue(),
            sample_rate=sample_rate,
            channels=channels,
            encoding="wav",
            duration_ms=int(total_frames * 1000 / sample_rate),
        )
