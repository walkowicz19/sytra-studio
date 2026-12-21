import io
import struct
import wave
from types import SimpleNamespace

from sytra_runner.voice_engine import VoiceRuntime, MODEL_ID, MODEL_REVISION


def pcm_wav(amplitude=12000, seconds=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<h", amplitude) * (16000 * seconds))
    return stream.getvalue()


def test_live_whisper_reuses_model_and_decodes_audio_in_memory(tmp_path):
    calls = []
    class Model:
        def transcribe(self, audio, **options):
            calls.append((audio, options))
            return [SimpleNamespace(text="Olá Sytra")], SimpleNamespace(language="pt", language_probability=.99)

    runtime = VoiceRuntime(tmp_path)
    runtime.model = Model()
    for partial in (True, False):
        result = runtime.transcribe(pcm_wav(), language="pt", partial=partial)
        assert result["text"] == "Olá Sytra"
        assert result["duration_sec"] == 1
    assert len(calls) == 2
    assert calls[0][0].shape == (16000,)
    assert calls[0][1]["beam_size"] == 1
    assert MODEL_ID == "Systran/faster-whisper-base" and len(MODEL_REVISION) == 40


def test_silence_does_not_load_or_call_model(tmp_path):
    runtime = VoiceRuntime(tmp_path)
    assert runtime.transcribe(pcm_wav(0))["text"] == ""
    assert runtime.model is None
