# MEDUNO 06M — Synthetic Medical MT Evaluation Seed

This is **not a verified clinical dataset**. All examples are manually drafted synthetic prompts with provisional reference translations and labels. Clinical bilingual review is required before any medical claims. Do not treat diagnostic token overlap as translation meaning or safety.

Run from repo root:

```bash
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/evaluate_medical_translation.py
PYTHONPATH=backend backend/.venv/bin/python -m pytest backend/tests/test_medical_benchmark_foundation.py -q -p asyncio -p no:cacheprovider
```

On a GPU environment *only after evaluating model licence terms*, optionally run actual models:

```bash
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/evaluate_medical_translation.py --run-model --device cuda
```

No sample audio exists yet, so there is **no ASR WER/CER, TTS quality, clinical safety score or end-to-end latency**. Next: consented voice recordings, ground truth, confidence/negation/dose annotations, ASR/TTS stage runners, frozen holdout set. Avoid inserting patient audio, names, IDs or health information in this dataset.
