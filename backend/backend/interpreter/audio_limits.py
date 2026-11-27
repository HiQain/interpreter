"""Bounded uncompressed PCM16 audio frame validation."""

MAX_PCM16_FRAME_DURATION_MS = 1000
MAX_PCM16_FRAME_BYTES = 384_000

# Redis events contain assembled utterances (default maximum 8 seconds),
# not individual frames. 4 MiB accommodates 8s at 192 kHz mono or
# 96 kHz stereo, plus the normal pre-roll. The limits are independent.
MAX_AUDIO_EVENT_BYTES = 4 * 1024 * 1024
MAX_AUDIO_EVENT_BASE64_CHARS = 4 * ((MAX_AUDIO_EVENT_BYTES + 2) // 3)


def validate_pcm16_frame(
    pcm: bytes,
    sample_rate: int,
    channels: int,
) -> None:
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not isinstance(channels, int) or channels <= 0:
        raise ValueError("channels must be positive")
    if not isinstance(pcm, (bytes, bytearray, memoryview)):
        raise ValueError("PCM16 frame must contain bytes")
    if not pcm:
        raise ValueError("PCM frame cannot be empty")

    byte_count = len(pcm)

    if byte_count > MAX_PCM16_FRAME_BYTES:
        raise ValueError("PCM16 audio frame exceeds byte limit")

    sample_frame_bytes = 2 * channels

    if byte_count % sample_frame_bytes:
        raise ValueError(
            "PCM16 frame must contain complete channel samples"
        )

    if byte_count * 1000 > (
        sample_rate
        * sample_frame_bytes
        * MAX_PCM16_FRAME_DURATION_MS
    ):
        raise ValueError(
            "PCM16 audio frame exceeds duration limit"
        )
