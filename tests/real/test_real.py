"""Real faster-whisper tests (CPU). Skipped unless faster-whisper is installed and WHISPER_TEST_MODEL points at a
downloaded faster-whisper snapshot folder (e.g. Moatgate's /data/models/hf/Systran/faster-whisper-base@<rev>).

    WHISPER_TEST_MODEL=<folder> pytest -q tests/real

The clip tests/audio/fox.wav was generated with ffmpeg's flite voice (see tests/audio/README.md): no recording of a
person.
"""

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
FOX = ROOT / "tests" / "audio" / "fox.wav"
MODEL = os.environ.get("WHISPER_TEST_MODEL")

try:
    import faster_whisper  # noqa: F401
    HAVE_FW = True
except ImportError:
    HAVE_FW = False

pytestmark = pytest.mark.skipif(not (HAVE_FW and MODEL and (Path(MODEL) / "model.bin").is_file()),
                                reason="needs faster-whisper and WHISPER_TEST_MODEL=<faster-whisper model folder>")


@pytest.fixture(scope="module")
def runner():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    env = {**os.environ, "MOATGATE_SOCKET": f"tcp:127.0.0.1:{port}", "MOATGATE_MODEL_PATHS": MODEL,
           "MOATGATE_CPU_THREADS": "4", "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    p = subprocess.Popen([sys.executable, "-m", "adapter.server"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            if httpx.get(base + "/ready", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    else:
        p.kill()
        raise AssertionError(p.stdout.read())
    yield base
    httpx.post(base + "/shutdown", timeout=5)
    out, _ = p.communicate(timeout=60)
    assert "whisper: closed" in out


def post(base, **data):
    return httpx.post(base + "/v1/audio/transcriptions", files={"file": ("fox.wav", FOX.read_bytes(), "audio/wav")},
                      data=data, timeout=300)


def test_json_and_language_detection(runner):
    r = post(runner)
    assert r.status_code == 200
    assert re.search(r"quick brown fox jumps over the lazy dog", r.json()["text"], re.I)
    v = post(runner, response_format="verbose_json").json()
    assert v["language"] == "en" and v["language_probability"] > 0.5
    assert abs(v["duration"] - 5.8) < 0.3 and v["segments"] and v["x_moatgate"]["cpu_threads"] == 4


def test_formats_and_words(runner):
    assert post(runner, response_format="text").text.lower().startswith("the quick brown fox")
    assert post(runner, response_format="srt").text.startswith("1\n00:00:00,000 --> ")
    assert post(runner, response_format="vtt").text.startswith("WEBVTT")
    r = httpx.post(runner + "/v1/audio/transcriptions",
                   files={"file": ("fox.wav", FOX.read_bytes(), "audio/wav")},
                   data={"response_format": "verbose_json", "timestamp_granularities[]": ["word", "segment"]},
                   timeout=300)
    words = [w for s in r.json()["segments"] for w in s.get("words", [])]
    assert len(words) >= 9 and all(w["end"] >= w["start"] for w in words)
    assert post(runner, response_format="xml").status_code == 400


def test_stream_events(runner):
    with httpx.stream("POST", runner + "/v1/audio/transcriptions",
                      files={"file": ("fox.wav", FOX.read_bytes(), "audio/wav")}, data={"stream": "true"},
                      timeout=300) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[-1] == "transcript.text.done" and "transcript.text.delta" in types
    assert re.search(r"quick brown fox", events[-1]["text"], re.I)


def test_bad_audio_is_a_400(runner):
    r = httpx.post(runner + "/v1/audio/transcriptions", files={"file": ("x.wav", b"not audio", "audio/wav")},
                   timeout=60)
    assert r.status_code == 400
