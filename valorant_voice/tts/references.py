"""Picks the reference clips that condition the model on one agent's voice."""

import json
import shutil
from pathlib import Path

import soundfile as sf

from .. import config
from ..data.manifest import read_transcripts
from ..data.split import assign_split
from ..data.text import text_key

REFERENCES_PER_AGENT = 3
MIN_REFERENCE_SECONDS = 3.0
MAX_REFERENCE_SECONDS = 12.0
TARGET_REFERENCE_SECONDS = 6.0


def choose_references(clips: list[tuple[str, float]], count: int = REFERENCES_PER_AGENT) -> list[str]:
    """From (clip_id, seconds) pairs, takes the `count` clips closest to 6 s inside the 3 to 12 s window.

    Only train-split clips are passed in, so a test line is never the voice sample for itself.
    """
    usable = [(abs(seconds - TARGET_REFERENCE_SECONDS), clip_id) for clip_id, seconds in clips
              if MIN_REFERENCE_SECONDS <= seconds <= MAX_REFERENCE_SECONDS]
    return [clip_id for _, clip_id in sorted(usable)[:count]]


def train_clips(agent: str, clean_dir: Path = config.CLEAN_DIR) -> list[tuple[str, float]]:
    """(clip_id, seconds) of the agent's train-split clips, the only ones allowed to be a voice sample."""
    folder = clean_dir / agent
    return [(clip_id, sf.info(folder / f"{clip_id}.wav").duration) for clip_id, text in read_transcripts(folder)
            if assign_split(text_key(text)) == "train"]


def selected_references(agent: str) -> list[str]:
    """The clips the dev-split selection run picked for this agent; empty when it has none."""
    if not config.SELECTION_FILE.is_file():
        return []
    result = json.loads(config.SELECTION_FILE.read_text(encoding="utf-8"))
    return result["agents"].get(agent, {}).get("clips", {}).get("selected", [])


def build_references(agent: str, clean_dir: Path = config.CLEAN_DIR, out_dir: Path = config.REFERENCE_DIR) -> list[str]:
    """Copies the chosen clips to reference/<agent>/. Returns their ids (empty when none qualify)."""
    folder = clean_dir / agent
    clips = train_clips(agent, clean_dir)
    chosen = selected_references(agent)
    # A rebuilt dataset may no longer hold a selected clip, or hold it outside the train split.
    if not chosen or not set(chosen) <= {clip_id for clip_id, _ in clips}:
        chosen = choose_references(clips)
    target = out_dir / agent
    if target.exists():
        shutil.rmtree(target)
    if chosen:
        target.mkdir(parents=True)
        for clip_id in chosen:
            shutil.copy(folder / f"{clip_id}.wav", target / f"{clip_id}.wav")
    return chosen


def reference_paths(agent: str, out_dir: Path = config.REFERENCE_DIR) -> list[Path]:
    return sorted((out_dir / agent).glob("*.wav"))
