# Phase 03 trusted ASR vocabulary integration — 2026-10-28

## Purpose

Validate that ASR vocabulary used during consultations comes from
authorized server-side records instead of browser-controlled hints.

## Repository checkpoint

- Branch: `phase/03-trusted-vocabulary`
- Implementation commit: `79d7bad3a888b198182c047208bb5bd394cf447e`
- Parent evidence commit: `89062cead0b146ecbdad7ec6c719799e0de2daa4`

## Automated validation

- Backend: 431 tests passed, 4 skipped
- Frontend: 140 tests passed
- Frontend lint: passed
- Frontend production build: passed
- Whitespace validation: passed

## Real database validation

The isolated SQLite database was initialized using the official
`python -m scripts.init_database` command.

- Alembic revision: `e8b4a1c7d390`
- `users.spoken_names_json`: present
- `consultation_access.asr_vocabulary_json`: present

Resolved patient Urdu vocabulary:

```text
('شعیب احمد', 'سر درد', 'چکر', 'بلڈ پریشر')
```

Resolved doctor English vocabulary:

```text
('Doctor Sarah', 'headache', 'dizziness', 'blood pressure')
```

A swapped role and an outsider both received no vocabulary.
Generic profile names were never converted into ASR hints.

## Authenticated WebSocket validation

The real FastAPI ASGI WebSocket path used production JWT
authentication, consultation authorization, trusted vocabulary
resolution, router wiring, protocol handling, and audio metadata.

```text
Join status: interpreter.waiting
Vocabulary source: server
Trusted count: 4
Rejected client count: 1
Raw vocabulary exposed: False
```

The browser deliberately submitted an untrusted replacement term.
It was rejected and did not replace the server vocabulary.

Vocabulary forwarded with the PCM frame and final stop flush:

```text
['شعیب احمد', 'سر درد', 'چکر', 'بلڈ پریشر']
```

## Result

Phase 03 trusted server-side ASR vocabulary integration passed.

Validated path:

```text
Database → consented provisioning → authorization
→ language resolver → authenticated WebSocket
→ trusted audio metadata → ASR request
```

Phase 02 separately validated actual Whisper Medium CUDA
recognition. Broader acceptance still requires multiple speakers
and formal Urdu WER/CER measurements.
