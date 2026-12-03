"""Neural voice activity detection for utterance segmentation.

Energy segmentation can only tell loud from quiet, so it has to wait out
a long hangover to be confident a turn ended, and it cannot tell a fan
or a keyboard from speech at all. Silero reports a speech probability
per frame, which ends a turn on speech stopping rather than on sound
stopping, so a much shorter hangover is safe.

The model is stateful: its recurrent state carries between frames, so
each stream gets its own detector while the ONNX session, which is the
expensive part, is shared.
"""
from __future__ import annotations

import math
import threading


# Silero v5 is trained on exactly this window at this rate, and the ONNX
# graph has the window baked in, so frames are buffered to fit it rather
# than passed through at whatever size the transport delivered.
SILERO_SAMPLE_RATE = 16000
SILERO_WINDOW_SAMPLES = 512
# v5 also expects the last 64 samples of the previous window in front of
# each one. The graph accepts input without them but then scores real
# speech near zero, so no turn would ever open.
SILERO_CONTEXT_SAMPLES = 64
SILERO_STATE_SHAPE = (2, 1, 128)


class SileroConfigurationError(RuntimeError):
    pass


def _load_session(model_path: str):
    try:
        import onnxruntime
    except ImportError as error:
        raise SileroConfigurationError(
            "Silero voice activity detection requires onnxruntime"
        ) from error

    options = onnxruntime.SessionOptions()
    # One frame at a time on a 512-sample window: extra threads cost
    # more in contention than they save, and the GPU is for the models
    # that actually need it.
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1

    try:
        return onnxruntime.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as error:
        raise SileroConfigurationError(
            f"Could not load Silero model at {model_path}: {error}"
        ) from error


def _to_mono_16k(pcm: bytes, sample_rate: int, channels: int):
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2")

    if channels > 1:
        complete = (samples.size // channels) * channels
        samples = samples[:complete]
        if samples.size == 0:
            return np.zeros(0, dtype=np.float32)
        samples = samples.reshape(-1, channels).mean(axis=1)

    audio = samples.astype(np.float32) / 32768.0

    if sample_rate != SILERO_SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(sample_rate, SILERO_SAMPLE_RATE)
        audio = resample_poly(
            audio,
            SILERO_SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32)

    return audio


class SileroStreamDetector:
    """One audio stream's share of a shared Silero session."""

    def __init__(self, session, *, session_lock=None):
        import numpy as np

        self._session = session
        self._lock = session_lock
        self._np = np
        self._state = np.zeros(
            SILERO_STATE_SHAPE,
            dtype=np.float32,
        )
        self._context = np.zeros(
            SILERO_CONTEXT_SAMPLES,
            dtype=np.float32,
        )
        self._pending = np.zeros(0, dtype=np.float32)
        # Carried forward when a frame is too short to fill a window, so
        # a turn is never judged on a probability of zero that only
        # means "not enough audio yet".
        self._probability = 0.0

    def probability(
        self,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
    ) -> float:
        np = self._np
        audio = _to_mono_16k(pcm, sample_rate, channels)

        if audio.size:
            self._pending = np.concatenate((self._pending, audio))

        highest = None

        while self._pending.size >= SILERO_WINDOW_SAMPLES:
            window = self._pending[:SILERO_WINDOW_SAMPLES]
            self._pending = self._pending[SILERO_WINDOW_SAMPLES:]
            value = self._probability_for(window)
            # The most speech-like window in this frame decides it:
            # speech starting inside an otherwise quiet frame has to
            # open the turn, or the onset is what gets clipped.
            highest = (
                value if highest is None else max(highest, value)
            )

        if highest is not None:
            self._probability = highest

        return self._probability

    def _probability_for(self, window) -> float:
        np = self._np
        framed = np.concatenate((self._context, window))
        self._context = window[-SILERO_CONTEXT_SAMPLES:]
        feed = {
            "input": framed.reshape(1, -1).astype(np.float32),
            "state": self._state,
            "sr": np.array(SILERO_SAMPLE_RATE, dtype=np.int64),
        }

        if self._lock is not None:
            with self._lock:
                outputs = self._session.run(None, feed)
        else:
            outputs = self._session.run(None, feed)

        if len(outputs) < 2:
            raise SileroConfigurationError(
                "Silero model must return a probability and a state"
            )

        self._state = np.asarray(outputs[1], dtype=np.float32)
        return float(np.asarray(outputs[0]).reshape(-1)[0])


class SileroDetectorFactory:
    """Loads the model once and hands each stream its own state."""

    def __init__(self, model_path: str, *, session_loader=None):
        if not str(model_path or "").strip():
            raise SileroConfigurationError(
                "Silero model path cannot be empty"
            )

        self.model_path = model_path
        self._session_loader = session_loader or _load_session
        self._session = None
        self._load_lock = threading.Lock()
        # ONNX Runtime sessions are safe to call concurrently, but the
        # state handed in and out is this stream's, so runs are
        # serialised to keep a frame's state with its own frame.
        self._session_lock = threading.Lock()

    def __call__(self) -> SileroStreamDetector:
        if self._session is None:
            with self._load_lock:
                if self._session is None:
                    session = self._session_loader(self.model_path)
                    self._verify(session)
                    self._session = session

        return SileroStreamDetector(
            self._session,
            session_lock=self._session_lock,
        )

    @staticmethod
    def _verify(session) -> None:
        try:
            names = {
                getattr(entry, "name", "")
                for entry in session.get_inputs()
            }
        except Exception:
            return

        missing = {"input", "state", "sr"} - names
        if missing:
            raise SileroConfigurationError(
                "Silero model does not take "
                + ", ".join(sorted(missing))
                + "; this build expects the v5 silero_vad.onnx, "
                "whose inputs are input, state and sr, but found "
                + ", ".join(sorted(names))
            )
