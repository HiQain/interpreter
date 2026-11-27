import base64
import io
import subprocess
import wave

from services.tts_service.worker import TTSWorker


class WindowsTTSWorker(TTSWorker):
    def synthesize_text(self, text):
        text = (text or "").strip()
        if not text:
            return {}

        script = r"""
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$text = [System.Text.Encoding]::UTF8.GetString(
    [Convert]::FromBase64String([Console]::In.ReadToEnd().Trim())
)
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$audio = New-Object System.IO.MemoryStream
try {
    $speaker.SelectVoice("Microsoft Zira Desktop")
    $speaker.SetOutputToWaveStream($audio)
    $speaker.Speak($text)
    $speaker.SetOutputToNull()
    [Console]::Out.Write(
        [Convert]::ToBase64String($audio.ToArray())
    )
}
finally {
    $speaker.Dispose()
    $audio.Dispose()
}
"""
        encoded_script = base64.b64encode(
            script.encode("utf-16le")
        ).decode("ascii")

        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                encoded_script,
            ],
            input=base64.b64encode(text.encode("utf-8")),
            capture_output=True,
            timeout=30,
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr.decode("utf-8", errors="replace")
            )

        wav_bytes = base64.b64decode(
            result.stdout.strip(), validate=True
        )

        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            if wav.getnframes() == 0:
                raise RuntimeError("Windows TTS produced empty audio")

        return {
            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "format": "wav",
            "sample_rate": sample_rate,
            "channels": channels,
            "audio": "",
        }


if __name__ == "__main__":
    WindowsTTSWorker().run()