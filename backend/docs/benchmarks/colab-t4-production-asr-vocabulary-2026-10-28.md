# Colab T4 production ASR vocabulary validation — 2026-10-28

## Purpose

Validate the Phase 02 language-specific ASR vocabulary path through the actual MEDUNO production classes:

- `RequestAwareASREngine`
- `LazyWhisperBackend`
- Whisper Medium on CUDA
- Urdu PCM audio recorded from the browser microphone

This is not a direct standalone Whisper experiment. The request metadata, language-code mapping, prompt construction, backend invocation, and result metadata all use the application code at commit `89d1937bfeefbdc00e69ddd200392251d69ad33f`.

## Environment

- GPU: NVIDIA Tesla T4, 15 GB
- PyTorch: 2.11.0+cu130
- Whisper: 20250625
- Model: `medium`
- Device: `cuda`
- Audio: 16 kHz, mono, PCM signed 16-bit
- Spoken sentence: `میرا نام شعیب احمد ہے`

## Results

| Case | Attempt 1 | Attempt 2 | Attempt 3 | Average | Exact name |
|---|---:|---:|---:|---:|---|
| No vocabulary | 0.647 s | 0.592 s | 0.582 s | 0.607 s | No |
| Urdu vocabulary `شعیب احمد` | 0.593 s | 0.591 s | 0.575 s | 0.586 s | Yes, 3/3 |

### Transcript without vocabulary

`میرا نام شویبانہ رہے`

### Transcript with Urdu vocabulary

`میرا نام شعیب احمد ہے`

## Model-load and memory observations

- Initial model load/CUDA warm-up: 16.922 seconds
- GPU memory allocated: 2.86 GB
- GPU memory reserved: 4.28 GB

## Conclusion

The production request-aware prompt path corrected the participant name on all three hot-inference attempts. It did not introduce a measurable latency penalty in this sample; average latency was slightly lower within ordinary run-to-run variation.

This validates the implementation for this speaker and phrase. It is not a general WER/CER claim. Broader acceptance still requires multiple speakers, names, microphones, and unrelated medical utterances to measure both improvement and prompt-induced error risk.
