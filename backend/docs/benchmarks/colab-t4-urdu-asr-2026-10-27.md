# MEDUNO Colab T4 Urdu ASR benchmark

Date: 2026-10-27  
Branch: `phase/01-stabilization`  
Validated application checkpoint: `bbf9938`  
GPU: NVIDIA Tesla T4 (15 GB)

## Validation completed

- Backend regression suite: 404 tests passed, 4 live Redis tests skipped when the test URL was absent.
- Live Redis integration suite: 4 tests passed.
- Frontend tests, lint, and production build passed.
- Blocking production warm-up validated.
- Warm resident gateway health: configured, running, and not failed.
- GitHub and Colab were synchronized at application checkpoint `bbf9938`.

## Model warm-up baseline

Exact staged cold warm-up:

| Stage | Time |
|---|---:|
| OpenAI Whisper Medium ASR | 28.18 s |
| NLLB-200 distilled 600M translation | 27.93 s |
| Piper English TTS | 3.12 s |
| Total | about 59 s |

Blocking warm-up keeps this cold-start cost outside a live consultation.

## End-to-end hot pipeline

Real Urdu microphone sample: `میرا نام شعیب ہے`

| Milestone | Time after speech submission |
|---|---:|
| Urdu transcript | 1.144 s |
| First translated English audio | 1.576 s |
| Final translated English audio | 1.590 s |

Observed output:

- ASR: `میرا نام شویف ہے`
- Translation: `My name is Shafie.`
- The pipeline worked, but the participant name was misrecognized.

## OpenAI Whisper Medium hot baseline

Five runs using production decoding settings:

| Run | Time | Transcript |
|---|---:|---|
| 1 (CUDA first-use cost) | 4.210 s | `میرا نام شویف ہے` |
| 2 | 0.589 s | `میرا نام شویف ہے` |
| 3 | 0.586 s | `میرا نام شویف ہے` |
| 4 | 0.559 s | `میرا نام شویف ہے` |
| 5 | 0.567 s | `میرا نام شویف ہے` |

True hot average for runs 2–5: approximately **0.575 s**.

## Name vocabulary experiment

| Configuration | Average | Correct `شعیب` |
|---|---:|---|
| Greedy, no prompt | 0.598 s | No |
| Beam 5, no prompt | 0.873 s | No |
| Greedy + Urdu participant name | 0.638 s | Yes |
| Beam 5 + Urdu participant name | 0.975 s | Yes |

Decision supported by this sample: keep greedy decoding. An Urdu-script participant-name prompt adds about 40 ms and fixes the tested name; beam search adds latency without fixing the unprompted error.

## Hallucination safety experiment

Unrelated recorded sentence:

`مجھے دو دن سے سر میں درد ہے اور مجھے چکر بھی آ رہے ہیں`

| Configuration | Average | Participant name injected |
|---|---:|---|
| No prompt | 1.259 s | No |
| Medical context only | 1.319 s | No |
| Medical context + Urdu participant name | 1.298 s | No |

On this sample, the participant vocabulary did not insert the participant name into unrelated speech.

## Latin versus Urdu name spelling

| Prompt | Average | Correct `شعیب` |
|---|---:|---|
| No prompt | 0.585 s | No (`شویف`) |
| Latin: `Shoaib Ahmed` | 0.592 s | No (`شویب`) |
| Mixed language + Latin name | 0.624 s | No (`شویب`) |
| Urdu: `شعیب احمد` | 0.619 s | Yes |

The existing Latin database name is not sufficient for this Urdu ASR correction. A production implementation needs a language-specific spoken-name/vocabulary field (for example, Urdu-script `شعیب احمد`) or another controlled transliteration source. It should not hard-code a specific participant.

## Next work

1. Design a language-specific, consent-safe consultation ASR vocabulary field.
2. Pass sanitized vocabulary through request metadata to the ASR backend.
3. Add unit tests for prompt construction, length limits, and untrusted input.
4. Re-run name and medical-sentence regression tests.
5. Only then compare Faster-Whisper variants for latency and accuracy.
6. Continue optimizing the remaining end-to-end latency toward the sub-one-second target.

The microphone WAV files and model caches were Colab runtime artifacts and were intentionally not committed.
