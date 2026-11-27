import os
import time
import base64
import tempfile
import subprocess
import re
import io
import wave
from pathlib import Path

import numpy as np

from shared.stream_client.redis_stream import RedisStreamClient
from shared.schemas.event_schema import TTSEvent


_END_PUNCT_RE = re.compile(r"[.!?؟۔]+$")


def _clean_text(t: str) -> str:
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t)
    return t


def _is_end_punct(t: str) -> bool:
    t = _clean_text(t)
    return bool(t) and bool(_END_PUNCT_RE.search(t))


def _wrap_pcm16_to_wav(pcm16_bytes: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm16_bytes or b"")
    return buf.getvalue()


def _float_to_pcm16_bytes(x) -> bytes:
    arr = np.asarray(x)
    if arr.size == 0:
        return b""
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float32, copy=False)
    arr = np.clip(arr, -1.0, 1.0)
    i16 = (arr * 32767.0).astype(np.int16)
    return i16.tobytes()


class _TTSBatcher:
    def __init__(self, max_wait_ms: int, min_chars: int, hard_max_chars: int):
        self.max_wait_ms = max_wait_ms
        self.min_chars = min_chars
        self.hard_max_chars = hard_max_chars
        self.state = {}  # session_id -> {buf, last_update}

    def push(self, session_id: str, text: str) -> str | None:
        now = time.monotonic()
        text = _clean_text(text)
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

        buf = _clean_text(buf)
        st["buf"] = buf
        st["last_update"] = now

        if len(buf) >= self.hard_max_chars:
            out = st["buf"]
            st["buf"] = ""
            return out

        if _is_end_punct(buf) and len(buf) >= max(12, self.min_chars // 2):
            out = st["buf"]
            st["buf"] = ""
            return out

        elapsed_ms = int((time.monotonic() - st["last_update"]) * 1000)
        if elapsed_ms >= self.max_wait_ms and len(buf) >= max(10, self.min_chars):
            out = st["buf"]
            st["buf"] = ""
            return out

        return None


class _PiperPersistent:
    """
    Keep one piper process alive:
      - write a phrase to stdin
      - read one line from stdout => path to wav
    Maintainer suggests using --output_dir and reading stdout for wav path. :contentReference[oaicite:1]{index=1}
    """

    def __init__(self, piper_bin: str, model: str, config: str | None):
        self.piper_bin = piper_bin
        self.model = model
        self.config = config or ""
        self.tmpdir_obj = tempfile.TemporaryDirectory(prefix="piper_out_")
        self.out_dir = self.tmpdir_obj.name
        self.proc: subprocess.Popen | None = None
        self._start()

    def _start(self):
        cmd = [self.piper_bin, "-m", self.model, "--output_dir", self.out_dir]
        if self.config:
            cmd += ["-c", self.config]

        # Important: text mode for stdout line reading, but we send utf-8 bytes safely
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,   # IMPORTANT: merge stderr into stdout
            text=True,
            bufsize=1,
        )
        # give it a tiny moment to boot
        time.sleep(0.05)

    def _restart(self):
        try:
            if self.proc:
                self.proc.kill()
        except Exception:
            pass
        self.proc = None
        self._start()

    def synth_wav(self, text: str, timeout_sec: float = 20.0) -> bytes | None:
        text = _clean_text(text)
        if not text:
            return None
        if not self.proc or self.proc.poll() is not None:
            self._restart()

        assert self.proc and self.proc.stdin and self.proc.stdout

        t0 = time.monotonic()
        try:
            # send one line
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()

            deadline = time.monotonic() + timeout_sec
            wav_path = None

            # Piper output varies by build; keep reading lines until we find a .wav path
            while time.monotonic() < deadline:
                line = self.proc.stdout.readline()
                if not line:
                    time.sleep(0.01)
                    continue

                s = line.strip()
                if not s:
                    continue

                # Find any token that looks like a wav path
                # Examples: "/tmp/.../piper_123.wav" or "piper_123.wav"
                tokens = s.split()
                for tok in tokens:
                    if tok.lower().endswith(".wav"):
                        wav_path = tok
                        break

                if wav_path:
                    break

            if not wav_path:
                print("[TTS] piper_persist: no wav path seen -> restart")
                self._restart()
                return None

            p = Path(wav_path)
            if not p.is_file():
                p2 = Path(self.out_dir) / wav_path
                if p2.is_file():
                    p = p2
                else:
                    print("[TTS] piper_persist: wav path not found on disk:", wav_path)
                    return None

            wav_bytes = p.read_bytes()
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

            ms = int((time.monotonic() - t0) * 1000)
            print(f"[TTS] piper_persist_ms={ms} text_chars={len(text)} wav_bytes={len(wav_bytes)}")
            return wav_bytes

        except Exception as e:
            print("[TTS] piper_persist error -> restart:", repr(e))
            self._restart()
            return None

class TTSWorker:
    def __init__(self):
        self.stream_client = RedisStreamClient(host="localhost", port=6379)

        self.input_stream = "text.out"
        self.output_stream = "audio.out"

        self.group_name = "tts-workers"
        self.consumer_name = "tts-1"

        self.use_piper = os.getenv("TTS_USE_PIPER", "1") == "1"

        self.piper_bin = os.getenv("PIPER_BIN", "piper").strip()
        self.piper_model = os.getenv("PIPER_MODEL", "").strip()
        self.piper_config = os.getenv("PIPER_CONFIG", "").strip()

        self.sample_rate = int(os.getenv("TTS_SAMPLE_RATE", "22050"))

        # batching
        self.batch_enabled = os.getenv("TTS_BATCH_ENABLED", "1") == "1"
        self.batch_max_wait_ms = int(os.getenv("TTS_BATCH_MAX_WAIT_MS", "260"))
        self.batch_min_chars = int(os.getenv("TTS_BATCH_MIN_CHARS", "18"))
        self.batch_hard_max_chars = int(os.getenv("TTS_BATCH_HARD_MAX_CHARS", "160"))

        self.batcher = _TTSBatcher(
            max_wait_ms=self.batch_max_wait_ms,
            min_chars=self.batch_min_chars,
            hard_max_chars=self.batch_hard_max_chars,
        )

        # backend choice: cli | python | cli_persist
        self.piper_backend = os.getenv("TTS_PIPER_BACKEND", "cli").strip().lower()

        self.voice = None
        self.voice_ready = False

        # persistent process object
        self.piper_persist: _PiperPersistent | None = None

        if self.use_piper and self.piper_backend == "python":
            self._init_piper_python()

        if self.use_piper and self.piper_backend == "cli_persist":
            self._init_piper_persist()

        print(
            "TTS Worker config | "
            f"TTS_USE_PIPER={'1' if self.use_piper else '0'} | "
            f"TTS_BATCH_ENABLED={'1' if self.batch_enabled else '0'} | "
            f"MAX_WAIT_MS={self.batch_max_wait_ms} | "
            f"TTS_PIPER_BACKEND={self.piper_backend} | "
            f"PIPER_MODEL={'SET' if self.piper_model else 'NOT_SET'}"
        )

    def _init_piper_python(self):
        try:
            if not self.piper_model:
                print("[TTS] python backend requested but PIPER_MODEL not set. Falling back to CLI.")
                self.piper_backend = "cli"
                return

            t0 = time.monotonic()
            from piper.voice import PiperVoice

            if self.piper_config:
                self.voice = PiperVoice.load(self.piper_model, self.piper_config)
            else:
                self.voice = PiperVoice.load(self.piper_model)

            try:
                cfg = getattr(self.voice, "config", None)
                if cfg and hasattr(cfg, "sample_rate"):
                    self.sample_rate = int(cfg.sample_rate)
            except Exception:
                pass

            self.voice_ready = True
            t1 = time.monotonic()
            print(f"[TTS] Piper python model loaded once in {int((t1 - t0) * 1000)}ms (sr={self.sample_rate})")

        except Exception as e:
            print("[TTS] Failed to init python piper backend, falling back to CLI:", repr(e))
            self.voice = None
            self.voice_ready = False
            self.piper_backend = "cli"

    def _init_piper_persist(self):
        try:
            if not self.piper_model:
                print("[TTS] cli_persist requested but PIPER_MODEL not set. Falling back to CLI.")
                self.piper_backend = "cli"
                return
            t0 = time.monotonic()
            self.piper_persist = _PiperPersistent(self.piper_bin, self.piper_model, self.piper_config or None)
            t1 = time.monotonic()
            print(f"[TTS] Piper persistent process started in {int((t1 - t0) * 1000)}ms")
        except Exception as e:
            print("[TTS] Failed to init cli_persist backend, falling back to CLI:", repr(e))
            self.piper_persist = None
            self.piper_backend = "cli"

    def _mock_payload(self, text: str) -> dict:
        fake = f"audio_binary_of: {text}"
        return {
            "audio_b64": base64.b64encode(fake.encode("utf-8")).decode("ascii"),
            "format": "text",
            "sample_rate": self.sample_rate,
            "channels": 1,
            "audio": fake,
        }

    def _piper_cli_wav(self, text: str) -> dict:
        if not self.piper_model:
            print("[TTS] PIPER_MODEL not set -> fallback mock")
            return self._mock_payload(text)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        try:
            cmd = [self.piper_bin, "-m", self.piper_model]
            if self.piper_config:
                cmd += ["-c", self.piper_config]
            cmd += ["-f", wav_path]

            t0 = time.monotonic()
            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            t1 = time.monotonic()

            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="ignore")[:500]
                print("[TTS] Piper CLI failed:", err)
                return self._mock_payload(text)

            with open(wav_path, "rb") as f:
                wav_bytes = f.read()

            if not wav_bytes or len(wav_bytes) < 512:
                print("[TTS] Piper CLI produced empty/too-small wav")
                return {}

            ms = int((t1 - t0) * 1000)
            print(f"[TTS] piper_cli_ms={ms} text_chars={len(text)} wav_bytes={len(wav_bytes)}")

            return {
                "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "format": "wav",
                "sample_rate": self.sample_rate,
                "channels": 1,
                "audio": "",
            }

        finally:
            try:
                os.remove(wav_path)
            except Exception:
                pass

    def _piper_persist_wav(self, text: str) -> dict:
        if not self.piper_persist:
            return self._piper_cli_wav(text)

        wav_bytes = self.piper_persist.synth_wav(text)
        if not wav_bytes or len(wav_bytes) < 512:
            return self._piper_cli_wav(text)

        return {
            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "format": "wav",
            "sample_rate": self.sample_rate,
            "channels": 1,
            "audio": "",
        }

    def _piper_python_wav(self, text: str) -> dict:
        # Keep your python backend as-is; you already see it produces no frames in your env.
        # If it returns nothing, we fallback.
        if not self.voice_ready or self.voice is None:
            return self._piper_cli_wav(text)

        t0 = time.monotonic()

        def ok_wav(wav_bytes: bytes) -> bool:
            return bool(wav_bytes) and len(wav_bytes) >= 1500 and wav_bytes[:4] == b"RIFF"

        try:
            if hasattr(self.voice, "synthesize_stream"):
                pcm_buf = io.BytesIO()
                wrote_any = False
                try:
                    for chunk in self.voice.synthesize_stream(text):
                        if chunk is None:
                            continue
                        if isinstance(chunk, (bytes, bytearray)) and len(chunk) > 0:
                            pcm_buf.write(chunk)
                            wrote_any = True
                        else:
                            try:
                                pcm = _float_to_pcm16_bytes(chunk)
                                if pcm:
                                    pcm_buf.write(pcm)
                                    wrote_any = True
                            except Exception:
                                pass
                except Exception:
                    wrote_any = False

                pcm_bytes = pcm_buf.getvalue()
                if wrote_any and pcm_bytes:
                    wav_bytes = _wrap_pcm16_to_wav(pcm_bytes, self.sample_rate)
                    if ok_wav(wav_bytes):
                        ms = int((time.monotonic() - t0) * 1000)
                        print(f"[TTS] piper_py_ms={ms} mode=stream_pcm text_chars={len(text)} wav_bytes={len(wav_bytes)}")
                        return {
                            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
                            "format": "wav",
                            "sample_rate": self.sample_rate,
                            "channels": 1,
                            "audio": "",
                        }

            print("[TTS] Piper python produced no frames -> fallback CLI", {"bytes": 44})
            return self._piper_cli_wav(text)

        except Exception as e:
            print("[TTS] Piper python synth failed -> fallback CLI:", repr(e))
            return self._piper_cli_wav(text)

    def synthesize_text(self, text: str) -> dict:
        text = _clean_text(text)
        if not text:
            return {}

        if not self.use_piper:
            return self._mock_payload(text)

        if self.piper_backend == "cli_persist":
            return self._piper_persist_wav(text)

        if self.piper_backend == "python":
            out = self._piper_python_wav(text)
            return out if out else self._mock_payload(text)

        out = self._piper_cli_wav(text)
        return out if out else self._mock_payload(text)

    def run(self):
        print("TTS Worker started... Listening on text.out")

        while True:
            events = self.stream_client.read_events(
                self.input_stream,
                self.group_name,
                self.consumer_name,
                count=20,
                block=500,
            )

            for message_id, data in events:
                self.stream_client.ack_event(self.input_stream, self.group_name, message_id)

                payload_in = data.get("payload") or {}
                text_in = (payload_in.get("text") or "").strip()
                if not text_in:
                    continue

                session_id = data.get("session_id")
                user_id = data.get("user_id")
                sequence = data.get("sequence")

                text_for_tts = text_in

                if self.batch_enabled:
                    flushed = self.batcher.push(session_id, text_in)
                    if not flushed:
                        continue
                    text_for_tts = flushed

                out_payload = self.synthesize_text(text_for_tts)
                if not out_payload:
                    continue

                tts_event = TTSEvent(
                    session_id=session_id,
                    user_id=user_id,
                    sequence=sequence,
                    payload=out_payload,
                )
                self.stream_client.publish_event(self.output_stream, tts_event)

                if self.batch_enabled:
                    print("Synthesized (batch flush) seq=", sequence, "chars=", len(text_for_tts))

            time.sleep(0.02)
if __name__ == "__main__":
    worker = TTSWorker()
    worker.run()
