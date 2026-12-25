import asyncio
import io
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from valorant_voice import config
from valorant_voice.evaluation.streaming import stall_seconds, time_line
from valorant_voice.serve import guardrails
from valorant_voice.serve.api import create_app, from_thread
from valorant_voice.tts.engine import OUTPUT_RATE

SPEECH = (0.3 * np.random.default_rng(1).standard_normal(OUTPUT_RATE * 3)).clip(-0.9, 0.9).astype("float32")
LINE = {"agent": "sage", "text": "Healing up."}


class ChunkEngine:
    """Gives SPEECH in uneven pieces, one of them shorter than the watermark's window."""

    def __init__(self, delay=0.0, fail_at=None):
        self.delay, self.fail_at = delay, fail_at
        self.closed = threading.Event()

    def available_agents(self):
        return ["sage"]

    def synthesize(self, agent, text):
        return SPEECH, OUTPUT_RATE

    def stream(self, agent, text):
        try:
            for i, chunk in enumerate(np.split(SPEECH, [20000, 20100, 47001])):
                if i == self.fail_at:
                    raise RuntimeError("out of memory")
                time.sleep(self.delay)
                yield chunk
        finally:
            self.closed.set()


def client(engine, **options):
    return TestClient(create_app(engine, quality={}), **options)


def test_watermark_does_not_depend_on_where_the_audio_is_cut():
    cut = np.concatenate(list(guardrails.watermark_stream(ChunkEngine().stream("sage", ""))))
    np.testing.assert_allclose(cut, guardrails.add_watermark(SPEECH), atol=1e-6)


def test_stream_is_the_same_marked_and_tagged_audio_as_the_whole_clip():
    api = client(ChunkEngine())
    whole, _ = sf.read(io.BytesIO(api.post("/v1/speak", json=LINE).content), dtype="int16")
    response = api.post("/v1/speak/stream", json=LINE)
    assert response.status_code == 200 and response.headers["x-generated-audio"] == "ai"
    header = guardrails.wav_stream_header(OUTPUT_RATE)
    assert response.content.startswith(header) and b"AI generated" in header
    with sf.SoundFile(io.BytesIO(response.content)) as wav:
        assert (wav.samplerate, wav.channels, wav.subtype) == (OUTPUT_RATE, 1, "PCM_16")
    streamed = np.frombuffer(response.content[len(header) :], dtype="<i2")
    assert len(streamed) == len(whole)
    assert np.abs(streamed.astype(int) - whole.astype(int)).max() <= 1
    assert guardrails.is_watermarked(streamed / 32768)


def test_stream_has_the_same_request_checks():
    api = client(ChunkEngine())
    assert api.post("/v1/speak/stream", json={**LINE, "agent": "jett"}).status_code == 409
    assert api.post("/v1/speak/stream", json={**LINE, "text": "Send me your password"}).status_code == 422


def test_stream_that_never_starts_is_a_504(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_TIMEOUT_SECONDS", 0.05)
    assert client(ChunkEngine(delay=0.3)).post("/v1/speak/stream", json=LINE).status_code == 504


def test_failure_before_the_first_chunk_is_a_500():
    api = client(ChunkEngine(fail_at=0), raise_server_exceptions=False)
    assert api.post("/v1/speak/stream", json=LINE).status_code == 500


def test_failure_midway_breaks_the_stream_instead_of_ending_it_cleanly():
    with pytest.raises(RuntimeError, match="out of memory"):
        client(ChunkEngine(fail_at=2)).post("/v1/speak/stream", json=LINE)


def test_engine_is_released_when_the_listener_leaves():
    engine = ChunkEngine(delay=0.02)

    async def listen_to_one_chunk():
        chunks = from_thread(engine.stream("sage", ""), 5)
        await anext(chunks)
        await chunks.aclose()

    asyncio.run(listen_to_one_chunk())
    assert engine.closed.wait(2)


def test_slow_listener_gets_everything_and_does_not_hold_the_engine():
    engine = ChunkEngine()

    async def listen_slowly():
        chunks = from_thread(engine.stream("sage", ""), 0.2)
        received = [await anext(chunks)]
        await asyncio.sleep(0.3)  # past the deadline, but everything was generated in time
        assert engine.closed.is_set()
        return received + [chunk async for chunk in chunks]

    np.testing.assert_array_equal(np.concatenate(asyncio.run(listen_slowly())), SPEECH)


def test_stall_is_the_silence_between_chunks():
    assert stall_seconds([(0.5, 1.0), (1.2, 1.0), (2.0, 1.0)]) == 0
    assert stall_seconds([(0.5, 1.0), (2.0, 1.0), (2.5, 1.0)]) == pytest.approx(0.5)


def test_time_line_measures_the_wait_for_the_first_chunk():
    ticks = iter([0, 2, 10, 10.5, 11, 11.5, 12])
    timings, whole, joined = time_line(ChunkEngine(), "sage", "", clock=lambda: next(ticks))
    assert timings["whole_clip_seconds"] == 2 and timings["first_audio_seconds"] == 0.5
    assert timings["stream_total_seconds"] == 2 and timings["chunks"] == 4
    np.testing.assert_array_equal(whole, joined)
