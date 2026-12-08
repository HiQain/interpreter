"""Sends a short made-up conversation to Langfuse.

Checks that Langfuse accepts and shows interpreter traces before a real
call depends on it. Nothing here touches the models: the turns are
fixed sample text with plausible timings.

    MEDUNO_LANGFUSE_ENABLED=1 \
    LANGFUSE_BASE_URL=http://localhost:3000 \
    LANGFUSE_PUBLIC_KEY=pk-lf-... \
    LANGFUSE_SECRET_KEY=sk-lf-... \
    python -m scripts.langfuse_demo_turn

The turns land in a new session named langfuse-demo-<time>.
"""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

from interpreter.conversation_trace import ConversationTracer


SAMPLE_TURNS = (
    (
        "patient-to-doctor", "ur", "en",
        "مجھے کل سے سینے میں درد ہے",
        "I have had chest pain since yesterday",
        "local_translategemma",
    ),
    (
        "doctor-to-patient", "en", "ur",
        "Does the pain spread to your arm?",
        "کیا درد آپ کے بازو تک جاتا ہے؟",
        "local_translategemma",
    ),
    (
        "patient-to-doctor", "ur", "en",
        "نہیں، صرف سینے میں ہے",
        "No, only in the chest",
        # Shows how a turn the backup model translated is flagged.
        "local_nllb",
    ),
)


def _turn(session_id, sequence, sample, finished_at_ms):
    direction, source, target, heard, translated, translator = sample
    event = SimpleNamespace(
        session_id=session_id,
        direction=direction,
        sequence=sequence,
        payload={
            "audio_ms": 2100,
            "voiced_ms": 1700,
            "segment_end_reason": "silence",
            "latency": {
                "speech_ended_at_ms": finished_at_ms - 1450,
                "segment_cut_at_ms": finished_at_ms - 1100,
            },
        },
    )
    pipeline = SimpleNamespace(
        context=SimpleNamespace(
            source_language=source,
            target_language=target,
        ),
        stage_elapsed_ms={"asr": 219, "translation": 412, "voice": 249},
        total_elapsed_ms=900,
        speech=SimpleNamespace(
            provider="local_faster_whisper",
            text=heard,
            metadata={"demo": True},
        ),
        translation=SimpleNamespace(
            provider=translator,
            text=translated,
            source_language=source,
            target_language=target,
        ),
        voice=SimpleNamespace(
            provider="local_piper",
            duration_ms=1900,
            sample_rate=22050,
        ),
    )
    return event, SimpleNamespace(pipeline=pipeline, deliverable=True)


def main() -> int:
    tracer = ConversationTracer.from_env()
    if tracer is None:
        print(
            "Langfuse tracing is off or incomplete: set "
            "MEDUNO_LANGFUSE_ENABLED=1, LANGFUSE_BASE_URL, "
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY",
            file=sys.stderr,
        )
        return 1

    # The samples present TranslateGemma as the primary model, whatever
    # this machine's .env says, so only the NLLB turn shows as a fallback.
    tracer.configured_translation_provider = "local_translategemma"

    session_id = f"langfuse-demo-{int(time.time())}"
    now_ms = time.time() * 1000

    for index, sample in enumerate(SAMPLE_TURNS):
        # Spread the turns a few seconds apart, as in a real exchange.
        finished_at_ms = now_ms - (len(SAMPLE_TURNS) - index) * 4000
        event, envelope = _turn(
            session_id,
            index + 1,
            sample,
            finished_at_ms,
        )
        tracer.record_turn(
            event,
            envelope,
            finished_at_ms=finished_at_ms,
        )

    # Flushes the background exporter before the process exits.
    tracer.shutdown()
    print(
        f"Sent {len(SAMPLE_TURNS)} turns. In Langfuse open "
        f"Sessions and look for {session_id}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
