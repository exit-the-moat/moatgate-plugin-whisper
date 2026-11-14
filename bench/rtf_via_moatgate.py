"""Measure the real-time factor of the whisper plugin through a running Moatgate (real mode, models downloaded and a
plan with the `large` and/or `base` topology applied).

    python bench/rtf_via_moatgate.py --url http://127.0.0.1:8090 --key sk-mg-... [--models whisper-base whisper-large-v3]

Synthesizes the clip from bench/gettysburg.txt with ffmpeg's flite voice (public-domain text, no recorded person),
does one warm-up run and three counted runs per model, and prints JSON with the runner's own RTF
(processing time / audio duration). Say which machine it ran on when you quote the numbers.
"""

import argparse
import json
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def make_clip() -> Path:
    out = Path(tempfile.mkdtemp()) / "gettysburg.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"flite=textfile={(HERE / 'gettysburg.txt').as_posix()}:voice=slt", "-ar", "16000", "-ac", "1",
                    "-y", str(out)], check=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--key", required=True)
    ap.add_argument("--models", nargs="+", default=["whisper-base", "whisper-large-v3"])
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    clip = make_clip().read_bytes()
    res = {"machine": platform.processor() or platform.machine(), "system": platform.platform(), "results": {}}
    for model in a.models:
        rtfs = []
        for i in range(a.runs + 1):
            r = httpx.post(a.url.rstrip("/") + "/v1/audio/transcriptions", headers={"Authorization": f"Bearer {a.key}"},
                           files={"file": ("gettysburg.wav", clip, "audio/wav")},
                           data={"model": model, "response_format": "verbose_json"}, timeout=900)
            r.raise_for_status()
            d = r.json()
            if i:
                rtfs.append(d["x_moatgate"]["rtf"])
        res["results"][model] = {"rtf_median": statistics.median(rtfs), "rtf_min": min(rtfs), "rtf_max": max(rtfs),
                                 "cpu_threads": d["x_moatgate"]["cpu_threads"], "clip_s": d["duration"]}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
