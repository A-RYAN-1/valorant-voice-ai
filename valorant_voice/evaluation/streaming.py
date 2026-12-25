"""Measures streamed against whole-clip synthesis on the held-out lines: the wait, the gaps, the quality."""

import json
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from statistics import mean, median

import numpy as np
import soundfile as sf

from .. import config
from ..tts.engine import OUTPUT_RATE, XttsEngine
from . import metrics
from .run import RESULTS_DIR, _embedder, _test_rows


def stall_seconds(arrivals: list[tuple[float, float]]) -> float:
    """Silence a listener hears between chunks, from (arrival time, seconds of audio) of each chunk."""
    stalled, runs_out = 0.0, None
    for arrived, seconds in arrivals:
        if runs_out is not None:
            stalled += max(0.0, arrived - runs_out)
        runs_out = max(arrived, runs_out or arrived) + seconds
    return stalled


def time_line(engine, agent: str, text: str, clock: Callable[[], float] = time.perf_counter):
    """One line both ways: its timings, the whole clip and the joined stream."""
    started = clock()
    whole, _ = engine.synthesize(agent, text)
    whole_seconds = clock() - started

    chunks, arrivals = [], []
    started = clock()
    for chunk in engine.stream(agent, text):
        chunks.append(chunk)
        arrivals.append((clock() - started, len(chunk) / OUTPUT_RATE))
    joined = np.concatenate(chunks)
    timings = {
        "whole_clip_seconds": whole_seconds,
        "first_audio_seconds": arrivals[0][0],
        "stream_total_seconds": arrivals[-1][0],
        "whole_real_time_factor": metrics.real_time_factor(whole_seconds, len(whole) / OUTPUT_RATE),
        "stream_real_time_factor": metrics.real_time_factor(arrivals[-1][0], len(joined) / OUTPUT_RATE),
        "stall_seconds": stall_seconds(arrivals),
        "chunks": len(chunks),
    }
    return timings, whole, joined


def run_stream_measurement(lines_per_agent: int = 10, engine=None) -> Path:
    from faster_whisper import WhisperModel

    engine = engine or XttsEngine()
    embed = _embedder()
    whisper = WhisperModel("small.en", device=config.DEVICE or "auto")
    lines = []
    for agent, rows in _test_rows(lines_per_agent).items():
        time_line(engine, agent, rows[0]["text"])  # warm-up: the model and this agent's latents are not timed
        for row in rows:
            timings, whole, joined = time_line(engine, agent, row["text"])
            real, real_rate = sf.read(config.CLEAN_DIR / row["audio_file"], dtype="float32")
            reference = embed(real, real_rate)
            line = {"agent": agent, **timings}
            for name, samples in (("whole", whole), ("stream", joined)):
                heard, _ = whisper.transcribe(samples, language="en")
                line[f"{name}_word_error_rate"] = metrics.word_error_rate(row["text"], " ".join(s.text for s in heard))
                line[f"{name}_speaker_similarity"] = metrics.cosine_similarity(embed(samples, OUTPUT_RATE), reference)
            lines.append(line)

    keys = [key for key in lines[0] if key != "agent"]
    result = {
        "date": date.today().isoformat(),
        "checkpoint": engine.checkpoint_dir or "base xtts_v2",
        "lines": len(lines),
        "lines_without_a_stall": sum(line["stall_seconds"] == 0 for line in lines),
        "mean": {key: round(mean(line[key] for line in lines), 4) for key in keys},
        "median": {key: round(median(line[key] for line in lines), 4) for key in keys},
        "per_line": [{k: v if isinstance(v, str) else round(v, 4) for k, v in line.items()} for line in lines],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{result['date']}-streaming.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out
