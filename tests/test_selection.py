import json

import numpy as np
import soundfile as sf

from valorant_voice import config
from valorant_voice.data.split import assign_split
from valorant_voice.data.text import text_key
from valorant_voice.evaluation import selection

RATE = 22050


class ClipEngine:
    """Sounds like the clips it was conditioned on: louder clips give a higher number."""

    checkpoint_dir = ""

    def condition(self, agent, paths):
        self.level = float(np.mean([sf.read(p)[0].mean() for p in paths]))

    def synthesize(self, agent, text):
        return np.full(RATE, self.level, dtype="float32"), RATE


class Silent:
    def transcribe(self, samples, language):
        return [], None


def test_selection_keeps_the_clips_that_score_best_on_dev_lines(tmp_path, monkeypatch):
    clean, manifests = tmp_path / "clean", tmp_path / "manifests"
    (clean / "sage").mkdir(parents=True)
    manifests.mkdir()
    texts = [f"Line number {i}" for i in range(300)]
    train = [i for i, text in enumerate(texts) if assign_split(text_key(text)) == "train"][:6]
    levels = {f"c{i}": 0.1 * (n + 1) for n, i in enumerate(train)}
    for i in train:
        sf.write(clean / "sage" / f"c{i}.wav", np.full(RATE * 6, levels[f"c{i}"], dtype="float32"), RATE)
    (clean / "sage" / "transcripts.csv").write_text("\n".join(f"c{i}|{texts[i]}" for i in train), encoding="utf-8")
    sf.write(clean / "sage" / "heard.wav", np.full(RATE, 0.5, dtype="float32"), RATE)
    for split in ("val", "test"):
        (manifests / f"{split}.csv").write_text("audio_file|text|speaker_name\nsage/heard.wav|Hi|sage", encoding="utf-8")
    monkeypatch.setattr(config, "CLEAN_DIR", clean)
    monkeypatch.setattr(config, "MANIFEST_DIR", manifests)
    monkeypatch.setattr(selection, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(selection, "train_clips", lambda agent: [(clip_id, 6.0) for clip_id in levels])

    # similarity falls with the distance from the real line's level, 0.5
    out = selection.run_selection(engine=ClipEngine(), embed=lambda s, r: np.array([1.0, np.mean(s) - 0.5]),
                                  whisper=Silent())

    result = json.loads(out.read_text(encoding="utf-8"))
    chosen = result["agents"]["sage"]["clips"]["selected"]
    assert sorted(round(levels[c], 1) for c in chosen) == [0.4, 0.5, 0.6]
    assert result["mean"]["selected"]["speaker_similarity"] == 1.0
    assert result["agents"]["sage"]["thin_test_set"] is True


def test_paired_interval_is_zero_for_identical_choices():
    assert selection.paired_interval([0.0, 0.0, 0.0]) == [0.0, 0.0]
