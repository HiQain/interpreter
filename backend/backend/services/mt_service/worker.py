import os
import re
import time
from collections import deque

# IMPORTANT: set thread env early (before torch import) for CPU speed
_MT_NUM_THREADS = int(os.getenv("MT_NUM_THREADS", "6"))
os.environ.setdefault("OMP_NUM_THREADS", str(_MT_NUM_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_MT_NUM_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(_MT_NUM_THREADS))

try:
    import torch
except Exception as e:
    raise RuntimeError(
        "torch not installed in this venv. Activate venv and install torch, then rerun MT."
    ) from e

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from shared.stream_client.redis_stream import RedisStreamClient
from shared.schemas.event_schema import TranslationEvent


def _basic_cleanup(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


_END_PUNCT_RE = re.compile(r"[.!?؟۔]+$")


def _is_end_punct(t: str) -> bool:
    t = _basic_cleanup(t)
    return bool(t) and bool(_END_PUNCT_RE.search(t))


class _MTBatcher:
    """
    Optional micro-batch (SAFE).
    Fixes the common bug: time-based flush must NOT be computed after last_update overwrite.
    Pattern:
      - push() updates buffer and returns immediate flush on punctuation/hard max.
      - maybe_flush() called in main loop for time-based flush.
    """

    def __init__(self, max_wait_ms: int, min_chars: int, min_emit_chars: int, hard_max_chars: int):
        self.max_wait_ms = max_wait_ms
        self.min_chars = min_chars
        self.min_emit_chars = min_emit_chars
        self.hard_max_chars = hard_max_chars
        self.state = {}  # session_id -> {buf, last_update}

    def push(self, session_id: str, text: str) -> str | None:
        now = time.monotonic()
        text = _basic_cleanup(text)
        if not text:
            return None

        st = self.state.get(session_id)
        if not st:
            st = {"buf": "", "last_update": now}
            self.state[session_id] = st

        buf = st["buf"]
        if not buf:
            buf = text
        else:
            if buf.endswith((" ", "۔", "؟", "!", ".", ",", "،")):
                buf = f"{buf}{text}"
            else:
                buf = f"{buf} {text}"

        buf = _basic_cleanup(buf)
        st["buf"] = buf
        st["last_update"] = now

        # hard flush
        if len(buf) >= self.hard_max_chars:
            out = st["buf"]
            st["buf"] = ""
            return out

        # flush on sentence end if decent length
        if _is_end_punct(buf) and len(buf) >= max(8, self.min_chars // 2):
            out = st["buf"]
            st["buf"] = ""
            return out

        # otherwise: wait for maybe_flush()
        return None

    def maybe_flush(self) -> list[tuple[str, str]]:
        """
        Returns list of (session_id, text_to_translate)
        """
        now = time.monotonic()
        out = []
        for sid, st in list(self.state.items()):
            buf = _basic_cleanup(st.get("buf", ""))
            if not buf:
                continue

            elapsed_ms = int((now - float(st.get("last_update", now))) * 1000)

            # time-based flush
            if elapsed_ms >= self.max_wait_ms and len(buf) >= self.min_emit_chars:
                st["buf"] = ""
                out.append((sid, buf))

        return out


class MTWorker:
    def __init__(self):
        self.stream_client = RedisStreamClient(host="localhost", port=6379)

        self.input_stream = "text.transcript"
        self.output_stream = "text.out"

        self.group_name = "mt-workers"
        self.consumer_name = "mt-1"

        # ---- Model selection ----
        # Default: NLLB (slow). For low-lat CPU demo: opus-mt-ur-en (Marian) is MUCH faster.
        self.model_name = os.getenv("MT_MODEL", "facebook/nllb-200-distilled-600M").strip()

        # NLLB language codes (only used if NLLB)
        self.src = os.getenv("MT_SRC", "urd_Arab").strip()
        self.tgt = os.getenv("MT_TGT", "eng_Latn").strip()

        # Detect if model is NLLB-like
        self.is_nllb = ("nllb" in self.model_name.lower()) or (os.getenv("MT_FORCE_NLLB", "0") == "1")

        # ---- Low latency knobs ----
        self.low_lat = os.getenv("MT_LOW_LAT", "0") == "1"

        # fast decode defaults
        self.ll_max_new_tokens = int(os.getenv("MT_LL_MAX_NEW_TOKENS", "40"))
        self.ll_num_beams = int(os.getenv("MT_LL_NUM_BEAMS", "1"))
        self.ll_no_repeat_ngram = int(os.getenv("MT_LL_NO_REPEAT_NGRAM", "2"))
        self.ll_repetition_penalty = float(os.getenv("MT_LL_REPETITION_PENALTY", "1.01"))

        # quality decode defaults (if LOW_LAT=0)
        self.max_new_tokens = int(os.getenv("MT_MAX_NEW_TOKENS", "128"))
        self.num_beams = int(os.getenv("MT_NUM_BEAMS", "4"))
        self.no_repeat_ngram_size = int(os.getenv("MT_NO_REPEAT_NGRAM", "3"))
        self.repetition_penalty = float(os.getenv("MT_REPETITION_PENALTY", "1.05"))

        # batching (optional)
        self.batch_enabled = os.getenv("MT_BATCH_ENABLED", "0") == "1"
        self.batch_max_wait_ms = int(os.getenv("MT_BATCH_MAX_WAIT_MS", "120"))
        self.batch_min_chars = int(os.getenv("MT_BATCH_MIN_CHARS", "18"))
        self.batch_min_emit_chars = int(os.getenv("MT_BATCH_MIN_EMIT_CHARS", "8"))
        self.batch_hard_max_chars = int(os.getenv("MT_BATCH_HARD_MAX_CHARS", "90"))

        self.batcher = _MTBatcher(
            max_wait_ms=self.batch_max_wait_ms,
            min_chars=self.batch_min_chars,
            min_emit_chars=self.batch_min_emit_chars,
            hard_max_chars=self.batch_hard_max_chars,
        )

        # perf
        torch.set_num_threads(_MT_NUM_THREADS)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        self.device = "cpu"

        print(f"[MT] Loading MT model {self.model_name} ({self.src} -> {self.tgt}) on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        # NLLB forced BOS token
        self.forced_bos_token_id = None
        if self.is_nllb:
            try:
                self.tokenizer.src_lang = self.src
                self.forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(self.tgt)
            except Exception:
                self.forced_bos_token_id = None

        # small recent dedupe to avoid repeating same chunk
        self._recent_out = deque(maxlen=6)

        print("[MT] Ready.")
        print(
            "[MT] Config | "
            f"MODEL={self.model_name} LOW_LAT={'1' if self.low_lat else '0'} "
            f"beams={(self.ll_num_beams if self.low_lat else self.num_beams)} "
            f"max_new_tokens={(self.ll_max_new_tokens if self.low_lat else self.max_new_tokens)} "
            f"no_repeat_ngram={(self.ll_no_repeat_ngram if self.low_lat else self.no_repeat_ngram_size)} "
            f"rep_penalty={(self.ll_repetition_penalty if self.low_lat else self.repetition_penalty)} "
            f"BATCH={'1' if self.batch_enabled else '0'} wait_ms={self.batch_max_wait_ms} "
            f"min_chars={self.batch_min_chars} threads={_MT_NUM_THREADS} nllb={'1' if self.is_nllb else '0'}"
        )

    def _generate(self, text: str) -> str:
        text = _basic_cleanup(text)
        if not text:
            return ""

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)

        gen_kwargs = {}

        # low-lat vs quality
        if self.low_lat:
            gen_kwargs.update(
                dict(
                    max_new_tokens=self.ll_max_new_tokens,
                    num_beams=self.ll_num_beams,
                    no_repeat_ngram_size=self.ll_no_repeat_ngram,
                    repetition_penalty=self.ll_repetition_penalty,
                    do_sample=False,
                )
            )
        else:
            gen_kwargs.update(
                dict(
                    max_new_tokens=self.max_new_tokens,
                    num_beams=self.num_beams,
                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                    repetition_penalty=self.repetition_penalty,
                    do_sample=False,
                )
            )

        if self.is_nllb and self.forced_bos_token_id is not None:
            gen_kwargs["forced_bos_token_id"] = self.forced_bos_token_id

        with torch.inference_mode():
            generated = self.model.generate(**inputs, **gen_kwargs)

        out = self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        out = _basic_cleanup(out)
        return out

    def translate(self, text: str) -> str:
        out = self._generate(text)

        # tiny dedupe guard (no hardcoded words)
        if out and self._recent_out and out == self._recent_out[-1]:
            return ""
        if out:
            self._recent_out.append(out)

        return out

    def run(self):
        print("[MT] Worker started...")
        print(f"[MT] Listening on {self.input_stream}")

        while True:
            events = self.stream_client.read_events(
                self.input_stream,
                self.group_name,
                self.consumer_name,
                count=10,
                block=500,
            )

            for message_id, data in events:
                # ack quickly to avoid backlog
                self.stream_client.ack_event(self.input_stream, self.group_name, message_id)

                meta = data.get("meta") or {}
                if meta.get("stage") not in (None, "final"):
                    continue

                payload = (data.get("payload") or {})
                src_text = _basic_cleanup(payload.get("text") or "")
                if not src_text:
                    continue

                session_id = data.get("session_id")
                user_id = data.get("user_id")
                sequence = data.get("sequence")

                # optional micro-batch
                if self.batch_enabled:
                    immediate = self.batcher.push(session_id, src_text)
                    if immediate is None:
                        continue
                    src_text = immediate

                t0 = time.monotonic()
                try:
                    out_text = self.translate(src_text)
                except Exception as e:
                    print("[MT] error:", repr(e))
                    continue
                t1 = time.monotonic()

                if not out_text:
                    continue

                ms = int((t1 - t0) * 1000)
                print(f"[MT] mt_ms={ms} chars_in={len(src_text)} | UR={src_text} | EN={out_text}")

                evt = TranslationEvent(
                    session_id=session_id,
                    user_id=user_id,
                    sequence=sequence,
                    payload={"text": out_text},
                )
                self.stream_client.publish_event(self.output_stream, evt)

            # time-based flush for batcher
            if self.batch_enabled:
                pending = self.batcher.maybe_flush()
                for sid, txt in pending:
                    # we need latest meta for sid; simplest safe behavior:
                    # publish using sid with dummy user/seq is NOT allowed,
                    # so we skip time-flush if meta isn't in-stream event.
                    # (We keep batching OFF by default for now.)
                    pass

            time.sleep(0.005)
if __name__ == "__main__":
    worker = MTWorker()
    worker.run()
