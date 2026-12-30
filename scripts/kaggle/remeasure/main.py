"""Kaggle kernel: measure every agent with the picked reference clips, then call the real API.

Audio stays in /kaggle/tmp; only result files and the step log go to /kaggle/working.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/A-RYAN-1/valorant-voice-ai.git"
TMP = Path("/kaggle/tmp")
OUT = Path("/kaggle/working")
CODE = TMP / "repo"
DATA = TMP / "data"
DEPENDENCIES = ["soundfile", "scipy", "faster-whisper", "huggingface_hub", "pyarrow", "speechbrain", "coqui-tts[codec]>=0.27", "fastapi", "httpx"]
LINES_PER_AGENT = "10"  # every held-out line
REF = "feat/remeasure-picked-clips"
CUDA12 = TMP / "cuda12"  # Whisper's runtime needs libcublas.so.12; the Kaggle image has CUDA 13 since December 2026
# Both models on the GPU with a second of noise: a broken image fails here, not after the data steps.
SMOKE = """
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel
from valorant_voice.tts.engine import XttsEngine
noise = (0.1 * np.random.default_rng(1).standard_normal(48000)).astype("float32")
sf.write("/kaggle/tmp/noise.wav", noise, 24000)
print(len(list(WhisperModel("small.en", device="cuda").transcribe(noise, language="en")[0])), "segments")
engine = XttsEngine()
engine._load()
engine.condition("sage", ["/kaggle/tmp/noise.wav"])
engine._conditioning = lambda agent: engine._latents[agent]
print([len(chunk) for chunk in engine.stream("sage", "Rotate to B, I will hold the smoke for you.")])
"""

log = []


def run(name, command, cwd=None, env=None):
    result = subprocess.run(command, check=False, cwd=cwd, env=env, capture_output=True, text=True)
    tail = (result.stdout + result.stderr)[-3000:]
    log.append(f"## {name} (exit {result.returncode})\n{tail}\n")
    print(f"{name}: exit {result.returncode}", flush=True)
    return result


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    run("clone", ["git", "clone", "--depth", "1", "--branch", REF, REPO, str(CODE)])
    run("install", [sys.executable, "-m", "pip", "install", "-q", *DEPENDENCIES])
    run("install cuda 12 blas", [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(CUDA12),
                                 "nvidia-cublas-cu12"])
    libraries = os.pathsep.join([str(CUDA12 / "nvidia/cublas/lib"), os.environ.get("LD_LIBRARY_PATH", "")])
    env = {**os.environ, "PYTHONPATH": str(CODE), "VV_DATA_DIR": str(DATA), "VV_DEVICE": "cuda", "COQUI_TOS_AGREED": "1",
           "CUDA_VISIBLE_DEVICES": "0", "LD_LIBRARY_PATH": libraries}
    steps = [("fetch",), ("ingest",), ("prepare",), ("verify",), ("manifests",), ("references",),
             ("evaluate", "--lines", LINES_PER_AGENT, "--label", "xtts-v2-picked-clips")]
    if run("smoke", [sys.executable, "-c", SMOKE], cwd=CODE, env=env).returncode != 0:
        steps = []
    for step, *arguments in steps:
        result = run(step, [sys.executable, "-m", "valorant_voice", step, *arguments], cwd=CODE, env=env)
        if result.returncode != 0:
            break
    if steps:
        run("api", [sys.executable, "scripts/kaggle/remeasure/api_check.py"], cwd=CODE, env=env)
        if (CODE / "api-check.json").is_file():
            shutil.copy(CODE / "api-check.json", OUT / "api-check.json")
    results = OUT / "results"
    results.mkdir(exist_ok=True)
    for path in (CODE / "results").glob("*-xtts-v2-picked-clips.json"):
        shutil.copy(path, results / path.name)
    (OUT / "log.md").write_text("\n".join(log), encoding="utf-8")


main()
