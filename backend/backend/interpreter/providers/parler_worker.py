from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
from contextlib import redirect_stdout


def _default_model_loader(model_name: str):
    from parler_tts import ParlerTTSForConditionalGeneration

    return ParlerTTSForConditionalGeneration.from_pretrained(
        model_name
    )


def _default_tokenizer_loader(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def _default_streamer_factory(
    model,
    *,
    device: str,
    play_steps: int,
):
    from parler_tts import ParlerTTSStreamer

    return ParlerTTSStreamer(
        model,
        device=device,
        play_steps=play_steps,
    )


def _default_wav_encoder(audio, sample_rate: int):
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(
        buffer,
        audio,
        sample_rate,
        format="WAV",
    )
    wav_bytes = buffer.getvalue()

    duration_ms = int(
        len(audio) * 1000 / sample_rate
    )

    return wav_bytes, duration_ms


def _seed_generator(seed: int) -> None:
    """Parler samples while generating.

    Without a fixed seed the same description produces a different voice
    on every turn, so one speaker could be heard as a different person
    from one sentence to the next.
    """
    if seed is None:
        return

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass


def build_parler_synthesizer(
    *,
    model_name: str,
    description: str,
    device: str = "cpu",
    seed: int | None = 0,
    model_loader=None,
    tokenizer_loader=None,
    wav_encoder=None,
    streamer_factory=None,
):
    model_loader = model_loader or _default_model_loader
    tokenizer_loader = (
        tokenizer_loader or _default_tokenizer_loader
    )
    wav_encoder = wav_encoder or _default_wav_encoder
    streamer_factory = (
        streamer_factory or _default_streamer_factory
    )

    model = model_loader(model_name)
    model = model.to(device)
    tokenizer = tokenizer_loader(model_name)

    description_tokenizer_name = (
        model.config.text_encoder._name_or_path
    )
    description_tokenizer = tokenizer_loader(
        description_tokenizer_name
    )

    desc = description_tokenizer(
        description,
        return_tensors="pt",
    )

    def synthesize(text: str):
        prompt = tokenizer(
            text,
            return_tensors="pt",
        )

        try:
            import torch
            inference_context = torch.inference_mode()
        except ImportError:
            from contextlib import nullcontext
            inference_context = nullcontext()

        _seed_generator(seed)

        with inference_context:
            generation = model.generate(
                input_ids=desc.input_ids.to(device),
                attention_mask=desc.attention_mask.to(device),
                prompt_input_ids=prompt.input_ids.to(device),
                prompt_attention_mask=(
                    prompt.attention_mask.to(device)
                ),
                do_sample=True,
            )

        audio = (
            generation
            .cpu()
            .numpy()
            .squeeze()
        )

        wav_bytes, duration_ms = wav_encoder(
            audio,
            model.config.sampling_rate,
        )

        return (
            wav_bytes,
            model.config.sampling_rate,
            duration_ms,
        )

    def stream(text: str, emit_chunk):
        import numpy as np

        prompt = tokenizer(
            text,
            return_tensors="pt",
        )
        streamer = streamer_factory(
            model,
            device=device,
            play_steps=10,
        )

        generation_error = []

        def generate():
            try:
                try:
                    import torch
                    inference_context = torch.inference_mode()
                except ImportError:
                    from contextlib import nullcontext
                    inference_context = nullcontext()

                _seed_generator(seed)

                with inference_context:
                    model.generate(
                        input_ids=desc.input_ids.to(device),
                        attention_mask=desc.attention_mask.to(device),
                        prompt_input_ids=prompt.input_ids.to(device),
                        prompt_attention_mask=(
                            prompt.attention_mask.to(device)
                        ),
                        do_sample=True,
                        streamer=streamer,
                    )
            except Exception as error:
                generation_error.append(error)
                end = getattr(streamer, "end", None)
                if callable(end):
                    end()

        thread = threading.Thread(
            target=generate,
            daemon=True,
        )
        thread.start()

        chunks = []

        for chunk in streamer:
            audio = np.asarray(
                chunk,
                dtype=np.float32,
            ).reshape(-1)

            if audio.size == 0:
                continue

            chunks.append(audio.copy())

            pcm = (
                np.clip(audio, -1.0, 1.0)
                * 32767.0
            ).astype("<i2").tobytes()

            if pcm:
                emit_chunk(
                    pcm,
                    model.config.sampling_rate,
                )

        thread.join()

        if generation_error:
            raise generation_error[0]

        if not chunks:
            raise RuntimeError(
                "Parler streamer produced no audio"
            )

        audio = np.concatenate(chunks)
        wav_bytes, duration_ms = wav_encoder(
            audio,
            model.config.sampling_rate,
        )

        return (
            wav_bytes,
            model.config.sampling_rate,
            duration_ms,
        )

    synthesize.stream = stream

    return synthesize


def run_worker(
    input_stream,
    output_stream,
    *,
    synthesize,
    stream_synthesize=None,
) -> None:
    for raw_line in input_stream:
        line = raw_line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
            text = str(request.get("text") or "").strip()

            if not text:
                raise ValueError("text cannot be empty")

            streaming = bool(request.get("stream"))

            if streaming:
                if stream_synthesize is None:
                    raise ValueError(
                        "streaming synthesizer is unavailable"
                    )

                chunk_index = 0

                def emit_chunk(audio, sample_rate):
                    nonlocal chunk_index

                    if not audio:
                        return

                    payload = {
                        "type": "chunk",
                        "audio_b64": base64.b64encode(
                            audio
                        ).decode("ascii"),
                        "sample_rate": int(sample_rate),
                        "channels": 1,
                        "encoding": "pcm_s16le",
                        "chunk_index": chunk_index,
                        "is_final": False,
                    }
                    output_stream.write(
                        json.dumps(
                            payload,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    output_stream.flush()
                    chunk_index += 1

                audio, sample_rate, duration_ms = (
                    stream_synthesize(text, emit_chunk)
                )

                payload = {
                    "type": "done",
                    "audio_b64": base64.b64encode(
                        audio
                    ).decode("ascii"),
                    "sample_rate": int(sample_rate),
                    "channels": 1,
                    "encoding": "wav",
                    "duration_ms": int(duration_ms),
                    "is_final": True,
                }
            else:
                audio, sample_rate, duration_ms = synthesize(text)

                payload = {
                    "audio_b64": base64.b64encode(
                        audio
                    ).decode("ascii"),
                    "sample_rate": int(sample_rate),
                    "channels": 1,
                    "encoding": "wav",
                    "duration_ms": int(duration_ms),
                }
        except Exception as error:
            payload = {
                "error": f"{type(error).__name__}: {error}"
            }

        output_stream.write(
            json.dumps(payload, ensure_ascii=False) + "\n"
        )
        output_stream.flush()

def main(
    argv=None,
    *,
    input_stream=None,
    output_stream=None,
    synthesizer_builder=build_parler_synthesizer,
) -> None:
    parser = argparse.ArgumentParser(
        description="Persistent MEDUNO Parler TTS worker"
    )
    parser.add_argument(
        "--model",
        required=True,
    )
    parser.add_argument(
        "--description",
        default="",
    )
    parser.add_argument(
        "--device",
        default="cpu",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Fixed sampling seed so the voice stays the same",
    )

    args = parser.parse_args(argv)

    with redirect_stdout(sys.stderr):
        synthesize = synthesizer_builder(
            model_name=args.model,
            description=args.description,
            device=args.device,
            seed=args.seed,
        )

    def quiet_synthesize(text):
        with redirect_stdout(sys.stderr):
            return synthesize(text)

    stream_synthesize = getattr(synthesize, "stream", None)

    if stream_synthesize is not None:
        def quiet_stream_synthesize(text, emit_chunk):
            with redirect_stdout(sys.stderr):
                return stream_synthesize(text, emit_chunk)
    else:
        quiet_stream_synthesize = None

    run_worker(
        input_stream or sys.stdin,
        output_stream or sys.stdout,
        synthesize=quiet_synthesize,
        stream_synthesize=quiet_stream_synthesize,
    )


if __name__ == "__main__":
    main()
