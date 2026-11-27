#!/usr/bin/env python3
"""MEDUNO 06M: evaluation-only MT harness; synthetic inputs, no network by default.

--run-model loads REAL LazyIndicTrans2Backend models; only run after model licence
review and on an appropriately provisioned environment. No data is written unless
--output is set; output may contain the input text, so treat it as sensitive.
Automatic string similarity is NOT a clinical safety score.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

PAIRS = {"ur-en": ("urd_Arab", "eng_Latn", "ai4bharat/indictrans2-indic-en-dist-200M"),
         "en-ur": ("eng_Latn", "urd_Arab", "ai4bharat/indictrans2-en-indic-dist-200M")}
ALLOWED_CRITICAL = {"negation", "dose", "number", "frequency", "drug", "allergy", "symptom", "duration", "timing", "instruction"}


def validate_cases(raw):
    if not isinstance(raw, list) or not raw:
        raise ValueError("Dataset must be a non-empty JSON list")
    result = []
    seen = set()
    for index, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(f"Case {index} must be a JSON object")
        if set(row) != {"id", "direction", "source", "reference", "critical", "review_status"}:
            raise ValueError(f"Case {index} has missing/unexpected fields")
        ident = row['id']
        if not isinstance(ident, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{2,40}', ident) or ident in seen:
            raise ValueError(f"Invalid or duplicate ID at {index}")
        seen.add(ident)
        if row['direction'] not in PAIRS:
            raise ValueError(f"Invalid direction at {index}")
        for field in ('source', 'reference'):
            value = row[field]
            if not isinstance(value, str) or not value.strip() or len(value) > 1500:
                raise ValueError(f"Invalid {field} at {index}")
        if not isinstance(row['critical'], list) or not row['critical'] or any(v not in ALLOWED_CRITICAL for v in row['critical']):
            raise ValueError(f"Invalid critical labels at {index}")
        if row['review_status'] != 'synthetic_unreviewed':
            raise ValueError('Only synthetic, unreviewed examples are accepted by this starter runner')
        result.append(row)
    return result


def simple_token_overlap(reference, hypothesis):
    """Diagnostic lexical overlap ONLY. NOT WER, semantic quality, or safety."""
    def tokenize(value):
        return re.findall(r'\w+', value.casefold(), flags=re.UNICODE)
    r = set(tokenize(reference))
    h = set(tokenize(hypothesis))
    return round(len(r & h) / len(r), 4) if r else 0.0


def score_translation(reference, hypothesis):
    if not hypothesis.strip():
        return {"nonempty": False, "token_overlap_diagnostic": 0.0}
    return {"nonempty": True, "token_overlap_diagnostic": simple_token_overlap(reference, hypothesis)}


def invoke_translation(backend, row):
    source, target, _ = PAIRS[row['direction']]
    return backend(text=row['source'], source_language=source, target_language=target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path(__file__).resolve().parents[2] / 'docs' / 'evaluation' / 'synthetic_medical_mt_seed.json')
    parser.add_argument('--run-model', action='store_true', help='Explicitly load real IndicTrans2 models (may download models)')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--output', type=Path, help='Optional JSON report; includes synthetic inputs and outputs')
    args = parser.parse_args()
    cases = validate_cases(json.loads(args.dataset.read_text(encoding='utf-8')))
    print(f'PASS: validated {len(cases)} SYNTHETIC, UNREVIEWED medical translation examples')
    print('Directions:', ', '.join(f'{d}={sum(x["direction"] == d for x in cases)}' for d in PAIRS))
    if not args.run_model:
        print('INFO: validation-only; no AI inference, downloads, GPU, network or clinical score')
        return
    from interpreter.providers.model_backends import LazyIndicTrans2Backend
    models = {}
    samples = []
    for item in cases:
        direction = item['direction']
        if direction not in models:
            models[direction] = LazyIndicTrans2Backend(model_name=PAIRS[direction][2], device=args.device, max_new_tokens=128, num_beams=1)
        start = time.perf_counter()
        output = invoke_translation(models[direction], item)
        elapsed = (time.perf_counter() - start) * 1000
        if not isinstance(output, str):
            raise RuntimeError('Model returned non-text translation')
        metric = score_translation(item['reference'], output)
        samples.append({'id': item['id'], 'direction': direction, 'source': item['source'], 'reference': item['reference'], 'hypothesis': output, 'critical': item['critical'], 'latency_ms': round(elapsed, 2), **metric})
        print(f'{item["id"]} {direction}: {elapsed:.0f} ms; text_present={metric["nonempty"]}')
    latencies = [s['latency_ms'] for s in samples]
    report = {'label': 'NON_CLINICAL_SYNTHETIC_BASELINE', 'model': {d: PAIRS[d][2] for d in models}, 'samples': samples,
              'latency_ms': {'median': round(statistics.median(latencies), 2), 'max': max(latencies)},
              'warning': 'No clinician reviewed these examples or outputs. Lexical overlap is NOT semantic accuracy. No patient use.'}
    print('PASS: completed real model calls; clinical validation NOT performed')
    if args.output:
        if args.output.exists():
            raise SystemExit('REFUSING to overwrite an existing report')
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Report written:', args.output)
    else:
        print('No report persisted (--output not supplied)')


if __name__ == '__main__':
    main()
