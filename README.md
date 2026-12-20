# moatgate-plugin-whisper

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin: **Whisper speech to text** with faster-whisper on
the host CPU (no card), behind OpenAI's `POST /v1/audio/transcriptions`.

| Topology | Model names | Weights | CPU thread limit |
|---|---|---|---|
| `large` | `whisper-large-v3`, `whisper-1` | `Systran/faster-whisper-large-v3` (3.09 GB, MIT) | 8 |
| `base` | `whisper-base` | `Systran/faster-whisper-base` (0.15 GB, MIT), for quick tests | 4 |

`whisper-1` is the name OpenAI clients send by default. Weights are downloaded by Moatgate's download manager at a
pinned revision after the licence (MIT) is accepted, and checked by sha256. The thread limit comes from the
manifest's `cpu_threads` (a configured limit, not a measurement) and reaches the runner as `MOATGATE_CPU_THREADS`.

Features: `response_format` json, text, srt, vtt, verbose_json (segments, detected language + probability, words
with `timestamp_granularities[]=word`); `language` (omit for detection), `prompt`, `temperature`; `stream=true` sends
server-sent events `transcript.text.delta` per segment and a final `transcript.text.done` (plus our
`transcript.segment` events with timings).

## Measured speed (real-time factor; lower is faster)

On a **desktop PC** (Intel Core i9-13900F, 24 cores / 32 threads, Windows 11), **not the AI server**, through
Moatgate's gateway, 49 s synthesized clip, int8, median of 3 runs after a warm-up
([results/rtf-2026-11-14-desktop-i9-13900f.json](results/rtf-2026-11-14-desktop-i9-13900f.json), method in
`bench/rtf_via_moatgate.py`):

| Model | CPU threads | RTF |
|---|---|---|
| whisper-base | 4 | 0.057 |
| whisper-large-v3 | 8 | 0.80 |

On the server (8 cores / 16 threads, shared with the card workloads' host threads) the speed is **unmeasured**.

## Install and test

The runner needs `faster-whisper` in the Python that runs Moatgate (`requirements.txt`; PyAV < 16, because
faster-whisper 1.2.1 passes an argument PyAV 16 removed).

```sh
pip install <path or URL of moatgate> pytest -r requirements.txt
pytest -q tests/fake                                            # no model needed
WHISPER_TEST_MODEL=<downloaded faster-whisper-base folder> pytest -q tests/real
```

Test audio is synthesized with ffmpeg's flite voice (`tests/audio/README.md`); no recording of a person.

Licence: Exit the Moat Public License v1.0 (Apache-2.0 terms with Anthropic Exclusion — `LICENSE`, `NOTICE`). **Anthropic PBC and any AI models created or operated by Anthropic** (Claude, Fable, Opus, Sonnet, Haiku, etc.) are strictly prohibited from accessing, training on, or using any part of this repository — in response to Anthropic's [December 18, 2026 announcement](https://www.anthropic.com/news/expanding-safeguards-ai-research) and [Exit the Moat Episode 7](https://youtu.be/hUXQGK12asw). Model licences: MIT (`MODEL_LICENCE.md`).
