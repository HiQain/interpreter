# MEDUNO Phase 06M-M2 — ASR evaluation (synthetic-only)

The 2-entry JSON manifest is **schema-only** and points to WAVs that do **not yet exist**. This is intentional: no speech accuracy claim is allowed without real audio.

Run default (no AI inference, no network, no WAV required):

```bash
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/evaluate_medical_asr.py
PYTHONPATH=backend backend/.venv/bin/python -m pytest backend/tests/test_medical_asr_benchmark.py -q -p asyncio -p no:cacheprovider
```

For future explicit inference on an evaluation GPU: place *synthetic spoken* 16-bit mono WAVs under `docs/evaluation/synthetic_audio/`, verify licences, then run `--run-model --device cuda`. This may download model weights. These tests only measure ASR WER/CER, not translation accuracy, medical appropriateness or clinical safety. Do not record or upload identifiable patient data.

Next: build consented balanced audio with reviewers, freeze a holdout set, expand from a two-entry manifest, and combine ASR + MT + TTS and latency measurements.
