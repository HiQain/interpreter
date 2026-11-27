from __future__ import annotations

import time

from interpreter.providers.model_backends import (
    LazyIndicTrans2Backend,
)

MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"

backend = LazyIndicTrans2Backend(
    model_name=MODEL,
    device="cpu",
    max_new_tokens=64,
    num_beams=1,
)

samples = [
    "Good morning",
    "Please open the window",
    "The appointment starts at nine o'clock",
]

for text in samples:
    started = time.perf_counter()

    output = backend(
        text=text,
        source_language="eng_Latn",
        target_language="urd_Arab",
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    print()
    print("EN:", text)
    print("UR:", output)
    print(f"Latency: {elapsed_ms:.1f} ms")
