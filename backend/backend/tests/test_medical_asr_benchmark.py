from __future__ import annotations
import json
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_medical_asr as asr

class MedicalASRBenchmarkTests(unittest.TestCase):
    def test_word_and_character_errors(self):
        exact = asr.transcript_errors('I do not have pain', 'I do not have pain')
        self.assertEqual(exact['word_errors'], 0)
        flip = asr.transcript_errors('I do not have pain', 'I do have pain')
        self.assertGreater(flip['word_errors'], 0)
        self.assertEqual(asr.aggregate_metrics([exact,flip])['wer'], 0.1)

    def test_urdu_normalization_and_diacritics(self):
        result = asr.transcript_errors('مُجھے درد نہیں', 'مجھے درد نہیں')
        self.assertEqual(result['word_errors'], 0)

    def test_invalid_or_non_synthetic_rejected(self):
        case = {'id':'ab01','direction':'ur-en','reference_transcript':'مجھے درد ہے', 'audio_path':'synthetic_audio/test.wav', 'split':'development','origin':'synthetic'}
        self.assertEqual(len(asr.validate_manifest([case])),1)
        with self.assertRaises(ValueError):
            asr.validate_manifest([case, case])
        with self.assertRaises(ValueError):
            asr.validate_manifest([{**case,'origin':'patient'}])
        with self.assertRaises(ValueError):
            asr.validate_manifest([{**case,'audio_path':'../private.wav'}])

    def test_real_backend_signature_adapter(self):
        class FakeWhisper:
            def __call__(self, *, pcm, sample_rate, channels, language):
                self.called = (pcm, sample_rate, channels, language)
                return SimpleNamespace(text='hello', detected_language='en')
        backend = FakeWhisper()
        actual = asr.invoke_asr(backend, {'direction':'en-ur'}, b'\x00\x00', 16000)
        self.assertEqual(actual.text,'hello')
        self.assertEqual(backend.called,(b'\x00\x00',16000,1,'en'))

    def test_pcm16_wav_reader_with_bounded_synthetic_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'synthetic.wav'
            with wave.open(str(path),'wb') as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(struct.pack('<160h', *([0]*160)))
            pcm, rate, channels = asr.read_wav_pcm16(path)
            self.assertEqual((len(pcm), rate, channels),(320,16000,1))

    def test_default_cli_never_infers_or_reads_audio(self):
        manifest = Path(__file__).resolve().parents[2]/'docs/evaluation/synthetic_asr_manifest.json'
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'report.json'
            code = asr.main(['--manifest',str(manifest),'--output',str(output)])
            self.assertEqual(code,0)
            self.assertFalse(output.exists())

if __name__ == '__main__':
    unittest.main()
