# drawbridge-plugin-whisper

A [Drawbridge](https://github.com/exit-the-moat/drawbridge) plugin: **Whisper large-v3 speech to text** with
faster-whisper on the host CPU (no card). OpenAI `POST /v1/audio/transcriptions` through Drawbridge's gateway; model
names `whisper-large-v3` and `whisper-1` (the default name OpenAI clients such as Open WebUI send).
`response_format`: json, text, srt, vtt, verbose_json.

Status: **skeleton with a real CPU runner**. `adapter/server.py` uses faster-whisper when it is installed and the
model is downloaded; that path is untested in this skeleton (the dependency and the ~3 GB model are not part of the
fake-mode CI). Without them, and in Drawbridge fake mode, it returns fake transcripts.

It shares the host CPU with the card workloads' host threads; Episode 0 measured 2-3x host-time inflation from a
concurrent job. Thread count and RAM are **unmeasured** until phase 0.

Licence: Apache-2.0 (`LICENSE`, `NOTICE`); model: MIT (`MODEL_LICENCE.md`).

## Test

```sh
pip install <path or URL of drawbridge> pytest
pytest -q tests/fake
```
