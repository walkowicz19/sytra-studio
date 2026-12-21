"""Persistent local multilingual Whisper recognition for live voice."""
from __future__ import annotations

import argparse
import base64
import hmac
import io
import json
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_ID = "Systran/faster-whisper-base"
MODEL_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
MODEL_FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]
MAX_AUDIO_BYTES = 4 * 1024 * 1024


class VoiceRuntime:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.lock = threading.Lock()
        self.model = None

    def load(self):
        with self.lock:
            if self.model is not None:
                return self.model
            from faster_whisper import WhisperModel
            from huggingface_hub import snapshot_download
            self.model_dir.mkdir(parents=True, exist_ok=True)
            stamp = self.model_dir / ".model-ready"
            complete = all((self.model_dir / name).is_file() and (self.model_dir / name).stat().st_size > 0
                           for name in MODEL_FILES)
            if not complete or not stamp.exists() or stamp.read_text().strip() != MODEL_REVISION:
                snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=str(self.model_dir),
                                  allow_patterns=MODEL_FILES)
            self.model = WhisperModel(str(self.model_dir), device="cpu", compute_type="int8",
                                      cpu_threads=max(2, min(6, (os.cpu_count() or 4) // 2)), num_workers=1)
            import numpy as np
            # Pay the decoder's cold-start cost during setup, without retaining audio.
            segments, _ = self.model.transcribe(np.zeros(8000, dtype=np.float32), language="en",
                                               beam_size=1, vad_filter=False, without_timestamps=True)
            list(segments)
            stamp.write_text(MODEL_REVISION, encoding="utf-8")
            return self.model

    def transcribe(self, wav_bytes, language=None, partial=False):
        import numpy as np
        if len(wav_bytes) > MAX_AUDIO_BYTES:
            raise ValueError("Audio request exceeds the live voice limit.")
        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                raise ValueError("Live voice expects mono PCM16 WAV audio.")
            samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            sample_rate = audio.getframerate()
        if sample_rate != 16000:
            # Compatibility with callers submitting a WAV at the capture rate.
            count = round(len(samples) * 16000 / sample_rate)
            samples = np.interp(np.arange(count) * sample_rate / 16000, np.arange(len(samples)), samples).astype(np.float32)
        duration = len(samples) / 16000
        if duration < 0.2 or float(np.sqrt(np.mean(samples ** 2))) < 0.0035:
            return {"text": "", "language": language or "", "duration_sec": duration}
        model = self.load()
        lang = language if isinstance(language, str) and language not in ("", "auto") else None
        # One persistent in-memory CPU model avoids GPU contention with the agent
        # LLM and disk round-trips for every partial transcript.
        with self.lock:
            segments, info = model.transcribe(samples, language=lang, beam_size=1,
                                              vad_filter=False, without_timestamps=True,
                                              condition_on_previous_text=False)
            text = " ".join(item.text.strip() for item in segments if item.text.strip()).strip()
        return {"text": text, "language": getattr(info, "language", "") or "",
                "language_probability": float(getattr(info, "language_probability", 0) or 0),
                "duration_sec": duration}


def make_handler(runtime, token, server_ref):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def authorized(self):
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token)

        def reply(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.authorized():
                return self.reply(401, {"error": "Unauthorized"})
            if self.path == "/health":
                self.reply(200, {"ok": True, "model_ready": runtime.model is not None, "model": MODEL_ID})
            else:
                self.reply(404, {"error": "Unknown operation"})

        def do_POST(self):
            if not self.authorized():
                return self.reply(401, {"error": "Unauthorized"})
            try:
                if self.path == "/shutdown":
                    self.reply(200, {"ok": True})
                    threading.Thread(target=server_ref["server"].shutdown, daemon=True).start()
                    return
                if self.path != "/stt":
                    return self.reply(404, {"error": "Unknown voice operation"})
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_AUDIO_BYTES * 2:
                    raise ValueError("Invalid audio body size.")
                data = json.loads(self.rfile.read(size))
                encoded = str(data.get("audio_base64", "")).split(",")[-1]
                result = runtime.transcribe(base64.b64decode(encoded, validate=True), data.get("language"),
                                            partial=bool(data.get("partial")))
                self.reply(200, result)
            except Exception as error:
                self.reply(400, {"error": str(error)})
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local Whisper live recognition")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    token = os.environ["SYTRA_VOICE_TOKEN"]
    runtime = VoiceRuntime(args.model_dir)
    runtime.load()
    ref = {}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(runtime, token, ref))
    ref["server"] = server
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
