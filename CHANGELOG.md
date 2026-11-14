# Changelog

## 1.1.0 (14 Nov 2026)

- Real faster-whisper runner on CPU: large-v3 (topology `large`) and base (topology `base`, quick tests), pinned HF revisions.
- verbose_json with detected language + probability and word timestamps; text, srt, vtt; `stream=true` (SSE).
- CPU thread limit from the manifest; RTF measured on a desktop PC (results/).
- Real tests with a synthesized clip (tests/real), `requirements.txt` (PyAV < 16).

## 1.0.0

- Plugin skeleton: manifest, fake fallback, fake tests, CI.
