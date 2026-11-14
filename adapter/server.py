"""Whisper runner: faster-whisper in-process on the CPU behind the Drawbridge runner contract.

`python -m adapter.server` loads faster-whisper from the downloaded snapshot (DRAWBRIDGE_MODELS_DIR) and transcribes
for real. `--fake` (Drawbridge fake mode) uses faster-whisper too if it is installed and the model is present (the
plan: "Whisper runs for real on CPU" in fake mode); otherwise it returns a fake transcript naming the upload size.

Untested with real faster-whisper in this skeleton: the dependency and the model download (~3 GB) are not part of the
fake-mode CI. response_format: json, text, srt, vtt, verbose_json.
"""

import argparse
import os
import tempfile
import threading
from pathlib import Path

from drawbridge_runner import Runner
from drawbridge_runner.fakes import fake_load
from fastapi import File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse


def _ts(t: float, sep: str) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int((s % 1) * 1000):03d}"


def render(segments: list, text: str, fmt: str, language: str, duration: float):
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt == "srt":
        return PlainTextResponse("\n".join(f"{i + 1}\n{_ts(s['start'], ',')} --> {_ts(s['end'], ',')}\n{s['text']}\n"
                                           for i, s in enumerate(segments)))
    if fmt == "vtt":
        return PlainTextResponse("WEBVTT\n\n" + "\n".join(f"{_ts(s['start'], '.')} --> {_ts(s['end'], '.')}\n"
                                                          f"{s['text']}\n" for s in segments))
    if fmt == "verbose_json":
        return {"task": "transcribe", "language": language, "duration": duration, "text": text,
                "segments": [{"id": i, **s} for i, s in enumerate(segments)]}
    if fmt == "json":
        return {"text": text}
    return JSONResponse({"error": {"message": f"response_format {fmt} is not supported",
                                   "type": "invalid_request_error", "param": "response_format"}}, status_code=400)


def find_model_dir() -> Path | None:
    root = Path(os.environ.get("DRAWBRIDGE_MODELS_DIR", "/data/models/hf"))
    for d in sorted(root.glob("Systran/faster-whisper-*@*")):
        if (d / "model.bin").is_file():
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    r = Runner("whisper", close_marker="whisper: closed")
    state: dict = {"model": None}
    lock = threading.Lock()

    def load(rr: Runner) -> None:
        rr.phase("loading", 0.1, "faster-whisper")
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError:
            if not a.fake:
                raise RuntimeError("faster-whisper is not installed")
            rr.log("faster-whisper not installed: fake transcripts")
            fake_load(rr, open_s=0.2, load_s=0.5, warm_s=0.3, cache_s=0)
            return
        d = find_model_dir()
        if d is None:
            if not a.fake:
                raise RuntimeError("no faster-whisper model in DRAWBRIDGE_MODELS_DIR; download it first")
            rr.log("no model downloaded: fake transcripts")
            fake_load(rr, open_s=0.2, load_s=0.5, warm_s=0.3, cache_s=0)
            return
        threads = int(os.environ.get("WHISPER_THREADS", "4"))
        state["model"] = WhisperModel(str(d), device="cpu", compute_type=os.environ.get("WHISPER_COMPUTE_TYPE", "int8"),
                                      cpu_threads=threads)
        rr.phase("warmup", 0.9, "ready to transcribe")

    @r.app.post("/v1/audio/transcriptions")
    async def transcribe(file: UploadFile = File(...), model: str = Form(""), response_format: str = Form("json"),
                         language: str | None = Form(None), prompt: str | None = Form(None)):
        data = await file.read()
        m = state["model"]
        if m is None:
            text = f"Fake transcription of {len(data)} bytes of audio from {file.filename or 'upload'}."
            return render([{"start": 0.0, "end": 2.0, "text": text}], text, response_format, language or "en", 2.0)
        with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "a.wav").suffix, delete=False) as f:
            f.write(data)
            tmp = f.name
        try:
            with lock:
                segs, info = m.transcribe(tmp, language=language, initial_prompt=prompt)
                segments = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]
        finally:
            os.unlink(tmp)
        text = " ".join(s["text"] for s in segments)
        return render(segments, text, response_format, info.language, info.duration)

    r.on_close(lambda: r.log("closing"))
    r.run(load)


if __name__ == "__main__":
    main()
