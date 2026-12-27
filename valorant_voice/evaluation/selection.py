"""Picks each agent's reference clips by measured similarity, then compares that choice on unseen lines.

Candidates are train clips, they are scored only on the dev (val) split, and the three choices
(random, closest to 6 s, selected) are compared only on the test split.
"""

import hashlib
import json
import random
from datetime import date
from statistics import mean

import numpy as np

from .. import config
from ..tts.engine import XttsEngine
from ..tts.references import (
    MAX_REFERENCE_SECONDS,
    MIN_REFERENCE_SECONDS,
    REFERENCES_PER_AGENT,
    choose_references,
    train_clips,
)
from .report import THIN_TEST_SET
from .run import RESULTS_DIR, _embedder, _test_rows, measure_line

METHODS = ("random", "nearest", "selected")


def best_clips(scores: dict[str, float], count: int = REFERENCES_PER_AGENT) -> list[str]:
    return sorted(scores, key=lambda clip_id: (-scores[clip_id], clip_id))[:count]


def paired_interval(differences: list[float], draws: int = 2000) -> list[float]:
    """95 percent bootstrap interval of the mean per-line difference between two choices."""
    values = np.asarray(differences, dtype=float)
    means = np.random.default_rng(0).choice(values, (draws, len(values))).mean(axis=1)
    return [round(float(q), 4) for q in np.quantile(means, [0.025, 0.975])]


def run_selection(lines_per_agent: int = 10, candidates: int = 8, engine=None, embed=None, whisper=None):
    engine = engine or XttsEngine()
    embed = embed or _embedder()
    if whisper is None:
        from faster_whisper import WhisperModel

        whisper = WhisperModel("small.en", device=config.DEVICE or "auto")
    dev_rows = _test_rows(lines_per_agent, split="val")

    agents, lines = {}, {method: [] for method in METHODS}
    for agent, test_rows in _test_rows(lines_per_agent).items():
        clips = train_clips(agent)
        usable = [clip_id for clip_id, seconds in clips if MIN_REFERENCE_SECONDS <= seconds <= MAX_REFERENCE_SECONDS]
        if not usable:
            continue

        def condition(clip_ids, agent=agent):
            engine.condition(agent, [config.CLEAN_DIR / agent / f"{clip_id}.wav" for clip_id in clip_ids])

        choice = {
            "random": random.Random(f"{config.SPLIT_SEED}:{agent}").sample(
                sorted(usable), min(REFERENCES_PER_AGENT, len(usable))),
            "nearest": choose_references(clips),
        }
        dev = dev_rows.get(agent, [])
        scores = {}
        if dev:
            for clip_id in choose_references(clips, candidates):
                condition([clip_id])
                scores[clip_id] = mean(measure_line(engine, embed, whisper, agent, row)[0] for row in dev)
        choice["selected"] = best_clips(scores) if scores else choice["nearest"]

        entry = {"lines": len(test_rows), "dev_lines": len(dev), "thin_test_set": len(test_rows) < THIN_TEST_SET,
                 "clips": choice}
        for method in METHODS:
            condition(choice[method])
            measured = [measure_line(engine, embed, whisper, agent, row) for row in test_rows]
            lines[method] += measured
            entry[method] = {"speaker_similarity": round(mean(m[0] for m in measured), 4),
                             "word_error_rate": round(mean(m[1] for m in measured), 4)}
        agents[agent] = entry
        print(agent, {method: entry[method]["speaker_similarity"] for method in METHODS}, flush=True)

    result = {
        "date": date.today().isoformat(),
        "checkpoint": engine.checkpoint_dir or "base xtts_v2",
        "manifest_sha1": hashlib.sha1((config.MANIFEST_DIR / "test.csv").read_bytes()).hexdigest(),
        "candidates": candidates,
        "lines": len(lines["selected"]),
        "mean": {method: {"speaker_similarity": round(mean(m[0] for m in lines[method]), 4),
                          "word_error_rate": round(mean(m[1] for m in lines[method]), 4)} for method in METHODS},
        "selected_minus": {
            other: {"speaker_similarity_95": paired_interval(
                        [s[0] - o[0] for s, o in zip(lines["selected"], lines[other])]),
                    "word_error_rate_95": paired_interval(
                        [s[1] - o[1] for s, o in zip(lines["selected"], lines[other])])}
            for other in ("random", "nearest")
        },
        "agents": agents,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{result['date']}-reference-selection.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out
