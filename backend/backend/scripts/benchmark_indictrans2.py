from __future__ import annotations

import time

from interpreter.providers.model_backends import (
    LazyIndicTrans2Backend,
)

MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"

backend = LazyIndicTrans2Backend(
    model_name=MODEL,
    device="cpu",
    max_new_tokens=64,
    num_beams=1,
)

samples = [
    "میرا نام شعیب ہے",
    "مجھے سینے میں درد ہو رہا ہے",
    "میں روزانہ پانچ ملی گرام دوا لیتا ہوں",
]

for text in samples:
    started = time.perf_counter()

    output = backend(
        text=text,
        source_language="urd_Arab",
        target_language="eng_Latn",
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    print()
    print("UR:", text)
    print("EN:", output)
    print(f"Latency: {elapsed_ms:.1f} ms")
