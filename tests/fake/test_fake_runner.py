from pathlib import Path

import httpx


def test_manifest_valid():
    from drawbridge.plugins.manifest import load_manifest
    m = load_manifest(Path(__file__).resolve().parents[2] / "drawbridge.yaml")
    assert m.id == "whisper" and m.topologies[0].cards == 0


def test_transcribe_formats(runner):
    base, _ = runner
    files = {"file": ("a.wav", b"RIFF....WAVEfmt ", "audio/wav")}
    r = httpx.post(base + "/v1/audio/transcriptions", files=files, data={"model": "whisper-1"}, timeout=10)
    assert r.status_code == 200 and "text" in r.json()
    r = httpx.post(base + "/v1/audio/transcriptions", files=files, data={"response_format": "srt"}, timeout=10)
    assert r.text.startswith("1\n00:00:00,000 --> ")
    r = httpx.post(base + "/v1/audio/transcriptions", files=files, data={"response_format": "vtt"}, timeout=10)
    assert r.text.startswith("WEBVTT")
    r = httpx.post(base + "/v1/audio/transcriptions", files=files, data={"response_format": "xml"}, timeout=10)
    assert r.status_code == 400
