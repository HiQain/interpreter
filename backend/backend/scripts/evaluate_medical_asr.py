#!/usr/bin/env python3
"""MEDUNO 06M-M2: offline ASR WER/CER baseline, with explicit real-model opt-in.

Default: verify synthetic manifest only; no model/network/audio playback.
--run-model: may download Whisper weights and use CPU/GPU; synthetic audio only.
Never provide clinical real audio/identifiers to this experimental script.
WER/CER evaluate transcript similarity, NOT translation meaning or clinical safety.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import unicodedata
import wave
from pathlib import Path

ALLOWED_DIRECTIONS = {"ur-en": "ur", "en-ur": "en"}
ALLOWED_SPLITS = {"development", "holdout"}
MAX_AUDIO_BYTES = 32 * 1024 * 1024
MAX_AUDIO_SECONDS = 60


def normalize_transcript(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError('Expected transcript text')
    value = unicodedata.normalize('NFKC', text).casefold()
    value = ''.join(ch for ch in value if unicodedata.category(ch) != 'Mn')
    value = re.sub(r'[^\w\s]', ' ', value, flags=re.UNICODE)
    return ' '.join(value.split())


def edit_distance(a: list[str], b: list[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def transcript_errors(reference: str, hypothesis: str) -> dict:
    ref = normalize_transcript(reference)
    hyp = normalize_transcript(hypothesis)
    reference_words = ref.split()
    hypothesis_words = hyp.split()
    if not reference_words or not ref:
        raise ValueError('Reference must contain nonempty normalized text')
    # Per-case WER may exceed 100% for insertion-heavy hypotheses.
    return {
        'word_errors': edit_distance(reference_words, hypothesis_words),
        'reference_words': len(reference_words),
        'character_errors': edit_distance(list(ref.replace(' ', '')), list(hyp.replace(' ', ''))),
        'reference_characters': len(ref.replace(' ', '')),
    }


def aggregate_metrics(samples: list[dict]) -> dict:
    if not samples:
        raise ValueError('No samples')
    keys = ('word_errors', 'reference_words', 'character_errors', 'reference_characters')
    total = {k: sum(int(s[k]) for s in samples) for k in keys}
    if not total['reference_words'] or not total['reference_characters']:
        raise ValueError('No reference units')
    return {
        'wer': round(total['word_errors'] / total['reference_words'], 6),
        'cer': round(total['character_errors'] / total['reference_characters'], 6),
        'total': total,
    }


def validate_manifest(obj) -> list[dict]:
    if not isinstance(obj, list) or not obj:
        raise ValueError('Manifest must be a non-empty JSON list')
    seen = set()
    cases = []
    for row in obj:
        if not isinstance(row, dict) or set(row) != {'id','direction','reference_transcript','audio_path','split','origin'}:
            raise ValueError('Invalid manifest fields')
        identifier = row['id']
        if not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_-]{2,40}', identifier) or identifier in seen:
            raise ValueError('Invalid or duplicate sample id')
        seen.add(identifier)
        if row['direction'] not in ALLOWED_DIRECTIONS or row['split'] not in ALLOWED_SPLITS:
            raise ValueError('Unknown direction or split')
        if row['origin'] != 'synthetic':
            raise ValueError('Only synthetic recordings allowed in this development tool')
        if not isinstance(row['reference_transcript'], str) or not row['reference_transcript'].strip() or len(row['reference_transcript']) > 1500:
            raise ValueError('Invalid reference transcript')
        transcript_errors(row['reference_transcript'], row['reference_transcript'])
        relative = row['audio_path']
        if not isinstance(relative, str) or not relative.endswith('.wav') or '\\' in relative:
            raise ValueError('Only relative WAV paths allowed')
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts or not path.parts or any(p.startswith('.') for p in path.parts):
            raise ValueError('Unsafe audio file path')
        cases.append(row)
    return cases


def read_wav_pcm16(path: Path) -> tuple[bytes,int,int]:
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing or symlink WAV file')
    if path.stat().st_size > MAX_AUDIO_BYTES:
        raise ValueError('WAV exceeds bounded size')
    with wave.open(str(path), 'rb') as input_audio:
        channels, width, rate, frames = input_audio.getnchannels(), input_audio.getsampwidth(), input_audio.getframerate(), input_audio.getnframes()
        if width != 2 or channels != 1 or rate not in {8000,16000,24000,32000,44100,48000} or frames < 1:
            raise ValueError('Expected mono PCM16 WAV at a supported sampling rate')
        if frames > MAX_AUDIO_SECONDS * rate:
            raise ValueError('WAV exceeds maximum duration')
        pcm = input_audio.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError('Incomplete WAV audio')
        return pcm, rate, channels


def invoke_asr(backend, row: dict, pcm: bytes, rate: int):
    return backend(pcm=pcm, sample_rate=rate, channels=1, language=ALLOWED_DIRECTIONS[row['direction']])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[2] / 'docs/evaluation/synthetic_asr_manifest.json')
    parser.add_argument('--run-model', action='store_true', help='Opt in to real Whisper inference and possible weights download')
    parser.add_argument('--model', default='medium', help='Whisper model name (real inference only)')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--output', type=Path, help='Optional report path; must not exist')
    args = parser.parse_args(argv)
    rows = validate_manifest(json.loads(args.manifest.read_text(encoding='utf-8')))
    print(f'PASS: {len(rows)} synthetic ASR manifest rows, {len(set(r["id"] for r in rows))} unique IDs')
    print('IMPORTANT: text schema validation is not audio or clinical accuracy verification')
    if not args.run_model:
        print('INFO: validation-only; no audio loaded, models downloaded or inference run')
        return 0
    # Verify all local audio paths before potentially expensive model download.
    audio_root = args.manifest.resolve().parent
    prepared = []
    for row in rows:
        path = audio_root / row['audio_path']
        if not path.resolve().is_relative_to(audio_root) or path.is_symlink():
            raise ValueError('Audio path escapes manifest directory')
        prepared.append((row, read_wav_pcm16(path)))
    from interpreter.providers.model_backends import LazyWhisperBackend
    backend = LazyWhisperBackend(model_name=args.model, device=args.device)
    results = []
    latencies = []
    for row, (pcm, rate, channels) in prepared:
        began = time.perf_counter()
        speech = invoke_asr(backend, row, pcm, rate)
        elapsed_ms = (time.perf_counter() - began) * 1000
        hypothesis = getattr(speech, 'text', '')
        result = transcript_errors(row['reference_transcript'], hypothesis)
        results.append({'id':row['id'],'direction':row['direction'],'split':row['split'], 'hypothesis':hypothesis, 'duration_ms':round(elapsed_ms,2), **result})
        latencies.append(elapsed_ms)
        print(f'{row["id"]}: ASR {elapsed_ms:.0f} ms; word edits {result["word_errors"]}/{result["reference_words"]}')
    report = {'label':'SYNTHETIC_ASR_BASELINE_NON_CLINICAL', 'model':args.model, 'device':args.device, 'n':len(results), 'overall':aggregate_metrics(results), 'results':results, 'median_inference_ms':round(statistics.median(latencies),2), 'warning':'Synthetic audio only; WER/CER are not medical accuracy, pilot clearance, or translation quality'}
    print('Baseline WER:', report['overall']['wer'], 'CER:', report['overall']['cer'])
    if args.output:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError('Refusing to overwrite report')
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Saved:', args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
