import os
import time
import math
import re
import binascii
from collections import deque

import numpy as np
from scipy.signal import resample_poly
from services.asr_service.windows_whisper import WhisperModel

from shared.stream_client.redis_stream import RedisStreamClient
from shared.schemas.event_schema import TranscriptEvent


_URDU_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def clean_text(t: str) -> str:
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t)

    words = t.split()
    filtered = []
    prev = None
    repeat = 0

    for w in words:
        if w == prev:
            repeat += 1
            if repeat < 2:
                filtered.append(w)
        else:
            repeat = 0
            filtered.append(w)
        prev = w

    return " ".join(filtered).strip()


def rms_i16(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float32) ** 2)))


def resample_16k(audio: np.ndarray, sr: int):
    target = 16000
    if sr == target:
        return audio.astype(np.float32)

    g = math.gcd(sr, target)
    up = target // g
    down = sr // g
    return resample_poly(audio, up, down).astype(np.float32)


def too_similar(a: str, b: str):
    a = clean_text(a)
    b = clean_text(b)

    if not a or not b:
        return False
    if a == b:
        return True

    sa = set(a.split())
    sb = set(b.split())
    if not sa or not sb:
        return False

    j = len(sa & sb) / len(sa | sb)
    return j >= 0.82


class SessionState:
    def __init__(self, sr: int):
        self.sr = sr
        self.buf = bytearray()
        self.voice_active = False
        self.last_voice = 0.0
        self.recent_finals = deque(maxlen=8)
        self.noise_floor = 120.0
        self.last_partial_at = 0.0
        self.last_partial_text = ""

    def reset(self, sr: int):
        self.sr = sr
        self.buf.clear()
        self.voice_active = False
        self.last_voice = 0.0
        self.recent_finals.clear()
        self.noise_floor = 120.0
        self.last_partial_at = 0.0
        self.last_partial_text = ""


class ASRWorker:
    def __init__(self):
        self.stream_client = RedisStreamClient(host="localhost", port=6379)
        self.input_stream = "audio.in"
        self.output_stream = "text.out"
        self.group_name = "asr-workers"
        self.consumer_name = "asr-1"

        model_name = os.getenv("ASR_MODEL", "tiny")
        device = os.getenv("ASR_DEVICE", "cpu")
        compute = os.getenv("ASR_COMPUTE", "int8")

        print(f"[ASR] Loading Whisper: {model_name}")
        self.model = WhisperModel(model_name, device=device, compute_type=compute)
        print("[ASR] Whisper ready.")

        self.sessions = {}

        self.voice_threshold = int(os.getenv("ASR_VOICE_THRESHOLD", "420"))
        self.silence_threshold = int(os.getenv("ASR_SILENCE_THRESHOLD", "210"))
        self.hang_ms = int(os.getenv("ASR_HANG_MS", "260"))
        self.min_audio_ms = int(os.getenv("ASR_MIN_AUDIO_MS", "350"))
        self.max_audio_ms = int(os.getenv("ASR_MAX_AUDIO_MS", "2200"))
        self.partial_every_ms = int(os.getenv("ASR_PARTIAL_EVERY_MS", "500"))
        self.partial_min_audio_ms = int(os.getenv("ASR_PARTIAL_MIN_AUDIO_MS", "700"))
        self.partial_window_ms = int(os.getenv("ASR_PARTIAL_WINDOW_MS", "1800"))

    def get_state(self, session_id, sr):
        st = self.sessions.get(session_id)
        if not st:
            st = SessionState(sr)
            self.sessions[session_id] = st
            return st

        if st.sr != sr:
            st.reset(sr)
        return st

    def tail_rms(self, st):
        tail_ms = 120
        samples = int(st.sr * (tail_ms / 1000))
        bytes_needed = samples * 2
        if len(st.buf) < bytes_needed:
            return 0
        i16 = np.frombuffer(st.buf[-bytes_needed:], dtype=np.int16)
        return rms_i16(i16)

    def transcribe(self, pcm: bytes, sr: int):
        audio_i16 = np.frombuffer(pcm, dtype=np.int16)
        if audio_i16.size < sr * 0.25:
            return None

        audio_float = audio_i16.astype(np.float32) / 32768.0
        audio_16k = resample_16k(audio_float, sr)

        model_started = time.perf_counter()
        segments, _info = self.model.transcribe(
            audio_16k,
            language="ur",
            beam_size=1,
            best_of=1,
            patience=1,
            temperature=0.0,
            vad_filter=False,
            vad_parameters=dict(min_silence_duration_ms=250),
            condition_on_previous_text=False,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.2,
            no_speech_threshold=0.55,
        )

        text = clean_text(" ".join(s.text.strip() for s in segments))
        print(f"[ASR MODEL] seconds={time.perf_counter() - model_started:.2f}", flush=True)

        normalized = re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()
        known_hallucinations = {
            "thank you for watching",
            "thanks for watching",
            "welcome to our channel",
            "welcome to the channel",
            "please subscribe to my channel",
            "subtitles by the amaraorg community",
            "subtitles by amaraorg community",
            "copyright osho international foundation",
        }
        if normalized in known_hallucinations:
            print(f"[ASR FILTER] hallucination rejected: {text!r}", flush=True)
            return None

        if text and len(set(text)) <= 2:
            return None
        if not text or len(text) < 2:
            return None
        if len(text.split()) > 24:
            return None

        uniq = len(set(text.split()))
        total = len(text.split())
        if total >= 8 and (uniq / total) < 0.45:
            return None

        return text

    def publish(self, session_id, user_id, sequence, text, stage: str):
        ev = TranscriptEvent(
            session_id=session_id,
            user_id=user_id,
            sequence=sequence,
            payload={"text": text},
            meta={"stage": stage},
        )
        self.stream_client.publish_event(self.output_stream, ev)

    def maybe_publish_partial(self, st, session_id, user_id, sequence, now_monotonic):
        duration_ms = int(len(st.buf) / (st.sr * 2) * 1000)
        if duration_ms < self.partial_min_audio_ms:
            return
        if (now_monotonic - st.last_partial_at) * 1000 < self.partial_every_ms:
            return

        win_samples = int(st.sr * (self.partial_window_ms / 1000))
        win_bytes = win_samples * 2
        pcm = bytes(st.buf[-win_bytes:]) if len(st.buf) > win_bytes else bytes(st.buf)

        text = self.transcribe(pcm, st.sr)
        st.last_partial_at = now_monotonic

        if not text or too_similar(text, st.last_partial_text):
            return

        st.last_partial_text = text
        print(f"[ASR] PARTIAL @ {time.strftime('%H:%M:%S')} : {text}")
        self.publish(session_id, user_id, sequence, text, "partial")

    def flush(self, st, session_id, user_id, sequence):
        had_voice = st.voice_active
        pcm = bytes(st.buf)
        duration_ms = int(len(st.buf) / (st.sr * 2) * 1000)

        st.buf.clear()
        st.voice_active = False
        st.last_partial_at = 0.0
        st.last_partial_text = ""

        if not had_voice or duration_ms < self.min_audio_ms:
            return

        text = self.transcribe(pcm, st.sr)
        if not text:
            return

        for old in st.recent_finals:
            if too_similar(text, old):
                return

        st.recent_finals.append(text)
        print(f"[ASR] FINAL @ {time.strftime('%H:%M:%S')} : {text}")
        self.publish(session_id, user_id, sequence, text, "final")

    def process_event(self, data):
        session_id = data.get("session_id")
        user_id = data.get("user_id")
        sequence = data.get("sequence")
        payload = data.get("payload") or {}
        meta = data.get("meta") or {}
        hex_audio = payload.get("audio_chunk")

        if not session_id or not user_id or sequence is None or not hex_audio:
            return

        try:
            sr = int(meta.get("sample_rate") or 48000)
        except Exception:
            sr = 48000

        st = self.get_state(session_id, sr)

        try:
            audio_bytes = binascii.unhexlify(hex_audio)
        except Exception:
            return

        st.buf.extend(audio_bytes)

        now = len(st.buf) / (st.sr * 2)
        tail = self.tail_rms(st)

        if not st.voice_active and tail < self.silence_threshold:
            st.noise_floor = (st.noise_floor * 0.92) + (tail * 0.08)
        voice_th = max(self.voice_threshold, st.noise_floor * 2.4)
        silence_th = max(self.silence_threshold, st.noise_floor * 1.25)

        if tail >= voice_th:
            st.voice_active = True
            st.last_voice = now

        if st.voice_active:
            self.maybe_publish_partial(st, session_id, user_id, sequence, now)

            since_voice = int((now - st.last_voice) * 1000)
            if since_voice > self.hang_ms and tail <= silence_th:
                self.flush(st, session_id, user_id, sequence)
                return

        if not st.voice_active:
            # Keep only 300 ms before speech starts.
            keep_bytes = int(st.sr * 0.3) * 2
            if len(st.buf) > keep_bytes:
                del st.buf[:-keep_bytes]
            return

        duration_ms = int(len(st.buf) / (st.sr * 2) * 1000)
        if duration_ms >= self.max_audio_ms:
            self.flush(st, session_id, user_id, sequence)

    def run(self):
        print("[ASR] Worker started...")

        while True:
            events = self.stream_client.read_events(
                self.input_stream,
                self.group_name,
                self.consumer_name,
                count=30,
                block=60,
            )

            for message_id, data in events:
                try:
                    self.process_event(data)
                except Exception as e:
                    print("[ASR] ERROR:", e)
                finally:
                    self.stream_client.ack_event(self.input_stream, self.group_name, message_id)

            time.sleep(0.001)


if __name__ == "__main__":
    ASRWorker().run()
