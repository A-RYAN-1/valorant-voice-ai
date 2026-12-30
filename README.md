<h1 align="center">Valorant Voice AI</h1>

<p align="center">
  Type a line, pick a Valorant agent, hear it in that agent's voice.<br>
  A speech pipeline: clean the lines you extracted from your own game, fine-tune XTTS-v2 on all agents, measure it against the zero-shot baseline, and serve it through a small API.
</p>

<p align="center">
  <a href="#how-it-works">How it works</a>
  &middot;
  <a href="#run-it-locally">Run locally</a>
  &middot;
  <a href="#legal-and-ethics">Legal and ethics</a>
  &middot;
  <a href="#status-and-roadmap">Roadmap</a>
</p>

<p align="center"><sub>Last updated: 2026-12-30 &middot; Runs locally only; not deployed yet</sub></p>

---

<p align="center"><img src="docs/images/agent-picker.png" alt="The web page with a list of agent voices and their measured speaker similarity and word error rate beside the text box, while a line is being spoken" width="720"></p>
<p align="center"><sub>The page speaking a line while the rest of it is still being generated. A stand-in engine plays a tone: no game audio is used in this picture.</sub></p>

## Contents

- [About](#about)
- [Try it live](#try-it-live)
- [Features](#features)
- [Why it exists](#why-it-exists)
- [How it works](#how-it-works)
- [Legal and ethics](#legal-and-ethics)
- [Engineering quality](#engineering-quality)
- [Run it locally](#run-it-locally)
- [Environment variables](#environment-variables)
- [Deployment](#deployment)
- [Status and roadmap](#status-and-roadmap)
- [Credits](#credits)

## About

Most voice-cloning demos are a pretrained model and a reference clip, with no way to tell whether the
result is any good. This project treats the voices as a machine-learning problem with numbers: a
dataset step that decides which lines are trained on, a fine-tune on the pooled voices of every agent,
and an evaluation on held-out lines that compares the fine-tuned model with the untouched baseline on
speaker similarity, word error rate and speed.

The product on top is deliberately small: `POST /v1/speak` with an agent and a text returns a WAV file,
and a one-page web UI does the same from a browser.

## Try it live

Not deployed yet, on purpose: the voices are Riot Games' property, so there is no public demo and no
weights are published (see [Legal and ethics](#legal-and-ethics)). To hear it, run it on your own
machine with audio you extracted from your own copy of the game.

## Features

- **Agent list is fixed**: the 29 playable agents. There is no upload of arbitrary reference audio, so
  the service cannot be used to clone a real person.
- **Dataset pipeline**: downloads the public voice-line dataset of 26 agents on Kaggle, resamples to
  22.05 kHz mono, trims silence, normalises loudness, drops clips outside 1.5 to 12 seconds, drops empty
  and repeated lines, and keeps only lines whose text Whisper hears in the clip. A per-agent audit table
  shows what was kept and dropped, and why.
- **Leak-free split**: a line's train, validation or test assignment is a hash of its text, so test lines
  are never trained on, a repeated line such as "Okay." never sits in both train and test, and nothing
  moves when more data is added.
- **Every agent with data, by measurement**: 26 agents are served by zero-shot cloning, because none of
  eight fine-tunes beat it. `GET /v1/agents` returns each agent's measured speaker similarity and word
  error rate, and the page lists only agents that have voice data and a measured result. Miks, Veto and
  Waylay stay unlisted: the public dataset has no lines for them. Table:
  [docs/per-agent-results.md](docs/per-agent-results.md).
- **API**: typed JSON request, text length cap, per-client rate limit, a 60 second synthesis timeout
  (504), every response labelled `X-Generated-Audio: ai`.
- **Streaming**: `POST /v1/speak/stream` sends the WAV while it is generated, and the page plays it as it
  arrives. On the 140 held-out lines the first sound comes after 0.44 s on average, against 1.71 s for the
  whole clip (measured below). The watermark runs across the pieces, so streamed audio carries the same mark
  as a whole clip. Generation runs apart from the connection: a slow listener, or one who leaves, does not
  hold the GPU.
- **Guardrails**: every WAV carries an inaudible keyed watermark (spread-spectrum noise 24 dB below the
  local speech level) and an "AI generated" comment tag in the file; a phrase blocklist
  ([`blocklist.txt`](valorant_voice/serve/blocklist.txt), threats and scam scripts) refuses text with
  422. Measured on generated speech-like audio, 30 runs per length: the mark is found in 30 of 30 clips of
  2 s or more, 29 of 30 at 1 s and 19 of 30 at 0.5 s; 200 unmarked clips per length scored at most z 3.0
  against the threshold of 5. It survives the 16-bit WAV, not MP3 or resampling, and anyone with the key
  can strip it, so it labels honest output and proves nothing against an adversary.
- **Evaluation harness**: speaker similarity (ECAPA-TDNN cosine), word error rate (Whisper hears the
  output), and real-time factor, written with the checkpoint and manifest hash.

## Why it exists

Speech ML is mostly data work and honest measurement. The goal is one project that shows the whole
loop end to end on a problem people care about, with every claim backed by a result file that names the
model and the data it came from.

## How it works

```
Hugging Face dataset   NgThVinh/ValorantAgentVoiceLines  (fetched on Kaggle, never committed)
  -> fetch             wav and source text per agent      python -m valorant_voice fetch
  -> ingest            clean 22.05 kHz mono clips         python -m valorant_voice ingest
  -> prepare           pair with text, drop repeats       python -m valorant_voice prepare
  -> verify            keep lines Whisper hears           python -m valorant_voice verify
  -> manifests         train / val / test, text-hash split  python -m valorant_voice manifests
  -> audit             kept, minutes and drops per agent  python -m valorant_voice audit
  -> references        3 voice samples per agent          python -m valorant_voice references
  -> fine-tune         XTTS-v2 on all agents (GPU)        valorant_voice/train/finetune.py
  -> evaluate          vs the zero-shot baseline          python -m valorant_voice evaluate
  -> serve             FastAPI and one web page           python -m valorant_voice serve
```

**One model for every agent.** XTTS-v2 conditions on a few seconds of reference audio. The fine-tune runs
once on the pooled lines of all agents, so the model learns the studio character of the game audio, and
each agent is selected at inference by that agent's reference clips. The baseline is the same model
without the fine-tune.

**Stack:** Python 3.12, PyTorch, coqui-tts (XTTS-v2), faster-whisper, speechbrain (ECAPA-TDNN), FastAPI.

## Results so far

**Dataset (measured 2026-10-24, Kaggle):** 12,164 lines fetched for 26 agents; 2,611 lines (148 minutes) kept after the length filter (1.5 to 12 s), repeat removal and the Whisper text check; 2,346 train, 125 val, 140 test. Per-agent table and the length histogram: [docs/dataset-audit.md](docs/dataset-audit.md). 
**Zero-shot XTTS-v2 baseline (measured 2026-10-24, Kaggle T4, `results/2026-10-24-xtts-v2-zero-shot.json`):** over 26 agents and 2 to 5 held-out test lines each (117 lines): speaker similarity 0.401 (ECAPA-TDNN cosine, higher is better), word error rate 0.072 (lower is better), real-time factor 0.67 mean and 0.46 typical (the mean includes the model load on the first line, 5.9 for astra; the harness now times after a warm-up). This is the row every fine-tune has to beat.

**Pooled multi-speaker fine-tune, first run (measured 2026-11-06, Kaggle, `results/2026-11-06-xtts-v2-pooled-finetune.json`):** 6 epochs on the 2,346 train lines (batch 3 x accumulation 5, learning rate 5e-6, 3,910 steps), evaluated on the same 117 lines:

| Model | Speaker similarity (higher) | Word error rate (lower) | Real-time factor (typical) |
|---|---|---|---|
| Zero-shot XTTS-v2 | 0.401 | 0.073 | 0.46 |
| Pooled fine-tune, 6 epochs | 0.427 | 0.111 | 0.48 |
| Pooled fine-tune, 2 epochs | 0.408 | 0.084 | 0.48 |
| Pooled, 3 epochs, lr 1e-6 | 0.403 | 0.127 | 0.50 |
| Pooled, 3 epochs, lr 2e-6 | 0.405 | 0.092 | 0.51 |
| Pooled, 2 epochs, lr 1e-6 | 0.400 | 0.097 | 0.51 |

Similarity rose on 14 of 26 agents (+0.026 overall) but word error rate got worse on 16 of 26 (0.073 to 0.111), so this run does not beat the baseline on the agreed rule (similarity up, error rate not worse). The per-agent test sets hold only 2 to 5 lines, so single-agent differences are noise. The 2-epoch run (same day, `results/2026-11-06-xtts-v2-pooled-finetune-2-epochs.json`) moves less: similarity +0.007, word error rate +0.011, so more training trades accuracy for similarity and neither run beats the baseline. A sweep of three lower-learning-rate runs (same day, one Kaggle session) gives similarity 0.400 to 0.405, no gain over 0.401, and word error rate 0.092 to 0.127, all above the baseline 0.073. Five pooled fine-tunes in total, none better than zero-shot cloning on these 117 lines; word error rate moves by 0.03 between runs with the same data, so differences of that size are noise at this test-set size. Next: a Sage-only fine-tune and a larger test set (done 2026-11-12, below).

**Streaming against whole clips (measured 2026-12-25, Kaggle GPU, `results/2026-12-25-streaming.json`):** zero-shot XTTS-v2 on all 140 held-out lines of 26 agents, each line generated both ways after a warm-up.

| Per line, mean | Whole clip | Streamed |
|---|---|---|
| Wait for the first sound | 1.71 s | **0.44 s** (slowest line 0.48 s) |
| Total time to generate | 1.71 s | 2.06 s |
| Real-time factor | 0.47 | 0.55 |
| Speaker similarity (higher) | 0.400 | 0.400 |
| Word error rate (lower) | 0.080 | 0.065 |

Every line starts sooner and none runs out of audio while playing. The price is about 20% more GPU time per line. The two word error rates are within the 0.03 that near-identical runs differ by, so streaming does not make speech clearer; it only does not make it worse. The times are taken at the model, without a network or the 10 ms the watermark holds back.

**Sage-only fine-tune and a larger test set (measured 2026-11-12, one Kaggle session, `results/2026-11-12-*.json`):** the baseline was re-measured on every held-out test line (140 lines, 26 agents), and each run is compared with it on the same lines.

| Model | Lines | Speaker similarity (higher) | Word error rate (lower) |
|---|---|---|---|
| Zero-shot XTTS-v2, all agents | 140 | 0.399 | 0.076 |
| Pooled, 3 epochs, lr 2e-6 (control) | 140 | 0.406 | 0.092 |
| Zero-shot XTTS-v2, Sage | 5 | 0.385 | 0.033 |
| Sage only, 3 epochs, lr 2e-6 | 5 | 0.413 | 0.067 |
| Sage only, 6 epochs, lr 5e-6 | 5 | 0.398 | 0.067 |

On 140 lines the pooled control gains 0.008 similarity and loses 0.016 word error rate, so it still does not beat zero-shot. Sage-only at lr 2e-6 gains 0.028 similarity on Sage's 5 test lines, with word error rate rising from 0.033 to 0.067 (one more wrong word in a handful of lines), so this is also not a win on the agreed rule. Sage has only 5 held-out lines, so single-agent differences stay within noise. Eight fine-tunes in total, none better than zero-shot cloning; the measured negative result and the evaluation harness are what this project shows.

**Best of three takes (measured 2026-12-30, Kaggle GPU, `results/2026-12-30-best-of-takes.json`):** each of the 140 held-out lines was generated three times; Whisper small.en picked the take closest to the text and Whisper medium.en, which had no part in the choice, judged it. Word error rate was 0.040 for one take and 0.034 for the best of three (95% interval of the per-line difference -0.014 to +0.003, which includes zero), similarity did not move, and a line took 5.94 s against 2.09 s. No measurable gain for about three times the wait, so the service still generates one take.

**Reference clip selection (measured 2026-12-27, Kaggle GPU, `results/2026-12-27-reference-selection.json`):** the voice sample is chosen from train clips. For each agent, 8 candidates were scored on the dev split only, the best 3 kept, and the three rules compared on the 140 held-out test lines of 26 agents.

| Reference clips | Speaker similarity (higher) | Word error rate (lower) |
|---|---|---|
| 3 random clips | 0.418 | 0.059 |
| 3 clips closest to 6 s (old rule) | 0.399 | 0.063 |
| 3 clips picked on the dev split (app rule now) | 0.424 | 0.083 |

Against the old rule, picked clips gain similarity (95% interval of the per-line difference +0.011 to +0.038; 19 of 26 agents improve), so the app now uses them. Two limits: against random clips the gain is not measurable (-0.006 to +0.020), and word error rate may be worse (-0.006 to +0.052 against the old rule, an interval that includes zero). Per-agent numbers are in the result file; agents with few test lines are flagged there (8 of 26). The per-agent figures on the page come from a re-measure with the picked clips (2026-12-30, `results/2026-12-30-xtts-v2-picked-clips.json`, same 140 lines): speaker similarity 0.418 and word error rate 0.063, against 0.399 and 0.076 on 2026-11-12 with the old rule. Speech is sampled, so word error rate moves between runs: the same clips measured 0.083 in the selection run. The same session called the real API: all 26 agents ready, whole and streamed speech answered for the three agents tried.

## Legal and ethics

The voice lines are Riot Games' copyright and the performances belong to the voice actors. This is an
unofficial, non-commercial fan and learning project, not affiliated with Riot Games. The rules it follows:

1. **No game audio and no trained weights are ever committed or hosted.** `data/`, `models/` and
   `outputs/` are git-ignored. The voice lines come from the public Hugging Face dataset
   `NgThVinh/ValorantAgentVoiceLines`, downloaded at run time on Kaggle. Its card declares no licence and
   the audio is Riot's, so a public copy is not permission: nothing here redistributes it.
2. **No public demo.**
3. **Fixed list of fictional characters.** Nothing accepts an uploaded voice.
4. **Output is labelled** with the `X-Generated-Audio: ai` header, a watermark and an in-file tag, and a footer on the page.
5. **Model licence:** XTTS-v2 is released under the Coqui Public Model License, which is non-commercial.
   Using it for this project is within that licence; selling anything built on it is not.

## Engineering quality

- `pytest` covers the audio helpers, ingest rules, the split (no clip in two splits, stable when data
  grows), the manifests, reference selection, the metrics and the API (limits, unknown agent, rate limit).
  The tests use generated tones, so they need no game audio and no GPU.
- Every setting comes from environment variables read in one module, `valorant_voice/config.py`.
- Results are JSON files in `results/` that record the checkpoint and the SHA-1 of the test manifest.
- CI runs lint, the unit tests and a build of the API image on every push; CodeQL runs weekly.

## Run it locally

Prerequisites: [mise](https://mise.jdx.dev) (it installs Python 3.12 from `mise.toml`), an NVIDIA GPU
for reasonable speed (CPU works and is slow), and the FFmpeg shared libraries on PATH, which PyTorch
2.9 and later need to read audio (Windows: `winget install Gyan.FFmpeg.Shared`; Debian or Ubuntu:
`apt install ffmpeg`).

```bash
mise install
mise exec -- python -m venv .venv
. .venv/Scripts/activate          # Windows Git Bash; on Linux/macOS: . .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[tts,data,evaluate,dev]"
pytest                             # no game audio needed
```

**The data.** The dataset covers 26 of the 29 agents (Miks, Veto and Waylay are not in it). The steps
below download about 2 GB, so run them on a Kaggle notebook or a machine you do not mind filling; a
single agent is `--agent sage`.

```bash
python -m valorant_voice fetch
python -m valorant_voice ingest
python -m valorant_voice prepare
python -m valorant_voice verify
python -m valorant_voice manifests
python -m valorant_voice audit
python -m valorant_voice references
python -m valorant_voice speak sage "Healing up, stay close."   # writes outputs/sage.wav
python -m valorant_voice serve                                  # http://127.0.0.1:8000
```

The first `speak` downloads the XTTS-v2 base model (about 1.8 GB) and, by running it, you accept its
non-commercial licence.

## Environment variables

All optional; the defaults work from a fresh clone. The full list with comments is `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `VV_DATA_DIR`, `VV_MODEL_DIR`, `VV_OUTPUT_DIR` | next to the code | local-only folders for audio, weights, output |
| `VV_CHECKPOINT_DIR` | empty | fine-tuned checkpoint folder; empty uses the base model |
| `VV_DEVICE` | empty | `cuda` or `cpu`; empty picks cuda when available |
| `VV_QUALITY_FILE` | the 2026-12-30 picked-clips result in `results/` | result file whose per-agent numbers `/v1/agents` and the page show |
| `VV_MAX_CHARS` | 300 | longest text the API accepts |
| `VV_RATE_LIMIT_PER_MINUTE` | 20 | requests per client per minute |
| `VV_REQUEST_TIMEOUT_SECONDS` | 60 | longest a synthesis may take before the API answers 504 |
| `VV_BLOCKLIST_FILE` | the shipped list | file of blocked phrases, one per line |
| `VV_WATERMARK_KEY` | a public default | key of the watermark sequence; set your own to make it yours |
| `VV_SPLIT_SEED` | 13 | seed of the train, val and test split |

## Deployment

Not deployed yet, by design (see [Legal and ethics](#legal-and-ethics)). There is no host, no Vercel,
Render or Hugging Face Space for this project. Training of the fine-tune runs on a free Kaggle or Colab
GPU session when the 6 GB laptop GPU is not enough; the checkpoint stays on the owner's machine.

The repository ships a `Dockerfile` for the API (CPU build of PyTorch, runs as a non-root user). It contains no
audio and no weights; mount them at run time:

```bash
docker build -t valorant-voice-api .
docker run --rm -p 8000:8000 -v ./data:/data -v ./models:/models -v ./outputs:/outputs valorant-voice-api
```

CI builds the image and checks that the package imports in it; the image is never pushed or hosted.

## Status and roadmap

Rewritten 2026-10-21 from a 40-line wrapper around one reference clip. What exists: the data pipeline,
the engine, the API and page, the evaluation harness and the tests. Results on agent voices are in [Results so far](#results-so-far).

Measured 2026-10-21 on the RTX 4050 laptop GPU with the base XTTS-v2 and a stand-in reference clip (a smoke
test of the engine and the API, not a quality result): after the first call, which loads the model and
computes the voice conditioning in about 28 s, a 2.4 s line is generated in 0.9 s (real-time factor 0.38),
using 1.8 GB of GPU memory.

- [x] Runnable package on Python 3.12 with tests
- [x] Baseline numbers: zero-shot XTTS-v2 on the held-out lines of every agent
- [x] Fine-tune comparison: eight runs, none beats zero-shot (see Results so far)
- [x] Every agent with data served and measured (2026-11-16)
- [x] Watermark, AI tag, blocklist and request timeout on the API (2026-11-24)
- [x] Streaming speech, 0.44 s to the first sound (2026-12-25)
- [x] CI (lint, unit tests, image build), CodeQL, Dependabot and a Dockerfile for the API (2026-12-09)

## Credits

Built by Aryan Deshmukh. Models: XTTS-v2 by Coqui (maintained by Idiap as `coqui-tts`), Whisper by
OpenAI through faster-whisper, ECAPA-TDNN by SpeechBrain. Valorant is a trademark of Riot Games.
