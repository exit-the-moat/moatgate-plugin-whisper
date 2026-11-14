"""Whisper runner: faster-whisper in-process on the CPU behind the Moatgate runner contract.

Real mode (`python -m adapter.server`): loads the CTranslate2 model from the snapshot Moatgate downloaded
(MOATGATE_MODEL_PATHS, set per topology), uses at most MOATGATE_CPU_THREADS threads (the manifest's limit), warms up
on one second of silence, then serves `POST /v1/audio/transcriptions`:

- `response_format`: json, text, srt, vtt, verbose_json (segments, language + probability, words with
  `timestamp_granularities[]=word`);
- `language` (omit it for automatic detection), `prompt`, `temperature`;
- `stream=true`: server-sent events `transcript.text.delta` per segment and a final `transcript.text.done` (the
  OpenAI streaming event names), plus `transcript.segment` events with timings (our extension).

Fake mode (`--fake`, Moatgate fake mode): real transcription if faster-whisper and the model are present, otherwise
fake transcripts naming the upload size.
"""

import argparse
import asyncio
import io
import json
import os
import threading
import time
from pathlib import Path

from fastapi import Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from moatgate_runner import Runner
from moatgate_runner.fakes import fake_load

FORMATS = ("json", "text", "srt", "vtt", "verbose_json")


def _ts(t: float, sep: str) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def render(segments: list, text: str, fmt: str, language: str, duration: float, extra: dict | None = None):
    if fmt == "text":
        return PlainTextResponse(text + "\n")
    if fmt == "srt":
        return PlainTextResponse("\n".join(f"{i + 1}\n{_ts(s['start'], ',')} --> {_ts(s['end'], ',')}\n{s['text']}\n"
                                           for i, s in enumerate(segments)))
    if fmt == "vtt":
        return PlainTextResponse("WEBVTT\n\n" + "\n".join(f"{_ts(s['start'], '.')} --> {_ts(s['end'], '.')}\n"
                                                          f"{s['text']}\n" for s in segments))
    if fmt == "verbose_json":
        out = {"task": "transcribe", "language": language, "duration": round(duration, 3), "text": text,
               "segments": segments}
        out.update(extra or {})
        return out
    return {"text": text}


def model_dir() -> Path | None:
    for p in os.environ.get("MOATGATE_MODEL_PATHS", "").split(os.pathsep):
        if p and (Path(p) / "model.bin").is_file():
            return Path(p)
    root = Path(os.environ.get("MOATGATE_MODELS_DIR", "/data/models/hf"))
    for d in sorted(root.glob("Systran/faster-whisper-*@*")):
        if (d / "model.bin").is_file():
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    r = Runner("whisper", close_marker="whisper: closed")
    state: dict = {"model": None, "dir": None}
    lock = threading.Lock()
    threads = int(os.environ.get("MOATGATE_CPU_THREADS", "4"))

    def load(rr: Runner) -> None:
        rr.phase("loading", 0.1, "loading model")
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError:
            if not a.fake:
                raise RuntimeError("faster-whisper is not installed")
            rr.log("faster-whisper not installed: fake transcripts")
            fake_load(rr, open_s=0.2, load_s=0.5, warm_s=0.3, cache_s=0)
            return
        d = model_dir()
        if d is None:
            if not a.fake:
                raise RuntimeError("no faster-whisper model in MOATGATE_MODEL_PATHS; download it in Moatgate first")
            rr.log("no model downloaded: fake transcripts")
            fake_load(rr, open_s=0.2, load_s=0.5, warm_s=0.3, cache_s=0)
            return
        t0 = time.time()
        state["model"] = WhisperModel(str(d), device="cpu",
                                      compute_type=os.environ.get("WHISPER_COMPUTE_TYPE", "int8"),
                                      cpu_threads=threads, num_workers=1)
        state["dir"] = d
        rr.log(f"loading model {d.name}: {time.time() - t0:.1f} s, {threads} CPU threads")
        rr.phase("warmup", 0.9, "warm-up on 1 s of silence")
        import numpy as np
        list(state["model"].transcribe(np.zeros(16000, dtype=np.float32), language="en")[0])
        r.metrics.update(model=str(d.name), cpu_threads=threads, requests=0, audio_s=0.0, busy_s=0.0)

    def run(data: bytes, language, prompt, temperature, words: bool, on_segment=None):
        m = state["model"]
        t0 = time.time()
        with lock:
            segs, info = m.transcribe(io.BytesIO(data), language=language or None, initial_prompt=prompt or None,
                                      temperature=temperature, word_timestamps=words, vad_filter=False)
            out = []
            for s in segs:
                seg = {"id": s.id - 1 if s.id else len(out), "seek": s.seek, "start": round(s.start, 3),
                       "end": round(s.end, 3), "text": s.text.strip(), "tokens": list(s.tokens),
                       "temperature": s.temperature, "avg_logprob": s.avg_logprob,
                       "compression_ratio": s.compression_ratio, "no_speech_prob": s.no_speech_prob}
                if words and s.words:
                    seg["words"] = [{"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3),
                                     "probability": round(w.probability, 4)} for w in s.words]
                out.append(seg)
                if on_segment:
                    on_segment(seg)
        busy = time.time() - t0
        r.metrics["requests"] = r.metrics.get("requests", 0) + 1
        r.metrics["audio_s"] = r.metrics.get("audio_s", 0.0) + info.duration
        r.metrics["busy_s"] = r.metrics.get("busy_s", 0.0) + busy
        return out, info, busy

    @r.app.post("/v1/audio/transcriptions")
    async def transcribe(request: Request):
        form = await request.form()
        up = form.get("file")
        if up is None or not hasattr(up, "read"):
            return JSONResponse({"error": {"message": "'file' is required", "type": "invalid_request_error",
                                           "param": "file"}}, status_code=400)
        fmt = str(form.get("response_format") or "json")
        if fmt not in FORMATS:
            return JSONResponse({"error": {"message": f"response_format {fmt} is not supported ({', '.join(FORMATS)})",
                                           "type": "invalid_request_error", "param": "response_format"}},
                                status_code=400)
        language = form.get("language")
        prompt = form.get("prompt")
        temperature = float(form.get("temperature") or 0.0)
        words = "word" in [str(v) for v in form.getlist("timestamp_granularities[]")] or \
            "word" in [str(v) for v in form.getlist("timestamp_granularities")]
        stream = str(form.get("stream") or "false").lower() in ("true", "1")
        data = await up.read()

        if state["model"] is None:  # fake mode without the model
            text = f"Fake transcription of {len(data)} bytes of audio from {up.filename or 'upload'}."
            segs = [{"id": 0, "start": 0.0, "end": 2.0, "text": text}]
            if stream:
                async def fake_gen():
                    yield "data: " + json.dumps({"type": "transcript.text.delta", "delta": text}) + "\n\n"
                    yield "data: " + json.dumps({"type": "transcript.text.done", "text": text}) + "\n\n"
                return StreamingResponse(fake_gen(), media_type="text/event-stream")
            return render(segs, text, fmt, language or "en", 2.0)

        if stream:
            loop = asyncio.get_running_loop()
            q: asyncio.Queue = asyncio.Queue()

            def worker():
                try:
                    segs, info, _busy = run(data, language, prompt, temperature, words,
                                            on_segment=lambda s: loop.call_soon_threadsafe(q.put_nowait, ("seg", s)))
                    loop.call_soon_threadsafe(q.put_nowait, ("done", (segs, info)))
                except Exception as e:  # noqa: BLE001
                    loop.call_soon_threadsafe(q.put_nowait, ("error", str(e)))

            threading.Thread(target=worker, daemon=True).start()

            async def gen():
                first = True
                while True:
                    kind, val = await q.get()
                    if kind == "seg":
                        delta = (" " if not first else "") + val["text"]
                        first = False
                        yield "data: " + json.dumps({"type": "transcript.text.delta", "delta": delta}) + "\n\n"
                        yield "data: " + json.dumps({"type": "transcript.segment", "id": val["id"],
                                                     "start": val["start"], "end": val["end"],
                                                     "text": val["text"]}) + "\n\n"
                    elif kind == "done":
                        segs, info = val
                        yield "data: " + json.dumps({"type": "transcript.text.done",
                                                     "text": " ".join(s["text"] for s in segs),
                                                     "language": info.language,
                                                     "duration": round(info.duration, 3)}) + "\n\n"
                        return
                    else:
                        yield "data: " + json.dumps({"type": "error", "error": {"message": val}}) + "\n\n"
                        return

            return StreamingResponse(gen(), media_type="text/event-stream")

        try:
            segs, info, busy = await asyncio.to_thread(run, data, language, prompt, temperature, words)
        except Exception as e:  # noqa: BLE001 - undecodable audio etc.
            return JSONResponse({"error": {"message": f"could not transcribe: {e}", "type": "invalid_request_error"}},
                                status_code=400)
        text = " ".join(s["text"] for s in segs)
        extra = {"language_probability": round(info.language_probability, 4),
                 "x_moatgate": {"processing_s": round(busy, 3),
                                "rtf": round(busy / info.duration, 4) if info.duration else None,
                                "cpu_threads": threads, "model": state["dir"].name}}
        return render(segs, text, fmt, info.language, info.duration, extra)

    r.on_close(lambda: r.log("closing"))
    r.run(load)


if __name__ == "__main__":
    main()
