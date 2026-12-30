"""Does generating several takes and keeping the clearest one lower the word error rate?

The take is picked the way the service could pick it: one Whisper model listens to each take and the
one closest to the requested text wins. It is then judged by a second, larger Whisper model, so the
choice is never scored by the model that made it.
"""

import hashlib
import json
import time
from datetime import date
from statistics import mean

from .. import config
from ..tts.engine import XttsEngine
from . import metrics
from .run import RESULTS_DIR, _embedder, _test_rows
from .selection import paired_interval

SELECTOR_MODEL = "small.en"
JUDGE_MODEL = "medium.en"


def best_take(errors: list[float]) -> int:
    """Index of the take with the lowest error; the earliest wins a tie."""
    return min(range(len(errors)), key=errors.__getitem__)


def _error(whisper, samples, text: str) -> float:
    heard, _ = whisper.transcribe(samples.astype("float32"), language="en")
    return metrics.word_error_rate(text, " ".join(segment.text for segment in heard))


def run_takes(lines_per_agent: int = 10, takes: int = 3, engine=None, embed=None, selector=None, judge=None):
    import soundfile as sf

    engine = engine or XttsEngine()
    embed = embed or _embedder()
    if selector is None or judge is None:
        from faster_whisper import WhisperModel

        device = config.DEVICE or "auto"
        selector = selector or WhisperModel(SELECTOR_MODEL, device=device)
        judge = judge or WhisperModel(JUDGE_MODEL, device=device)

    single, best = [], []
    for agent, rows in _test_rows(lines_per_agent).items():
        for row in rows:
            real, real_rate = sf.read(config.CLEAN_DIR / row["audio_file"], dtype="float32")
            generated, errors, seconds = [], [], []
            for _ in range(takes):
                started = time.perf_counter()
                samples, rate = engine.synthesize(agent, row["text"])
                errors.append(_error(selector, samples, row["text"]))
                seconds.append(time.perf_counter() - started)
                generated.append((samples, rate))
            target = embed(real, real_rate)
            for picked, into, spent in ((0, single, seconds[0]), (best_take(errors), best, sum(seconds))):
                samples, rate = generated[picked]
                into.append((metrics.cosine_similarity(embed(samples, rate), target),
                             _error(judge, samples, row["text"]), spent))
        print(agent, len(rows), "lines", flush=True)

    def summary(measured):
        return {"speaker_similarity": round(mean(m[0] for m in measured), 4),
                "word_error_rate": round(mean(m[1] for m in measured), 4),
                "seconds_per_line": round(mean(m[2] for m in measured), 2)}

    result = {
        "date": date.today().isoformat(),
        "checkpoint": engine.checkpoint_dir or "base xtts_v2",
        "manifest_sha1": hashlib.sha1((config.MANIFEST_DIR / "test.csv").read_bytes()).hexdigest(),
        "takes": takes,
        "selector": SELECTOR_MODEL,
        "judge": JUDGE_MODEL,
        "lines": len(best),
        "one_take": summary(single),
        "best_of_takes": summary(best),
        "best_minus_one": {
            "speaker_similarity_95": paired_interval([b[0] - s[0] for b, s in zip(best, single)]),
            "word_error_rate_95": paired_interval([b[1] - s[1] for b, s in zip(best, single)]),
        },
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{result['date']}-best-of-takes.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out
