"""The HTTP API: list agents, turn text into speech as an agent."""

import asyncio
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Iterator
from contextlib import closing
from pathlib import Path
from typing import Protocol

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .. import config
from ..agents import AGENTS
from ..evaluation.report import load_quality
from ..tts.engine import OUTPUT_RATE
from .guardrails import encode_wav, is_blocked, to_pcm16, watermark_stream, wav_stream_header

STATIC_DIR = Path(__file__).parent / "static"
AI_HEADER = {"X-Generated-Audio": "ai"}
TOO_SLOW = "Synthesis took too long, try a shorter text"


class Engine(Protocol):
    def available_agents(self) -> list[str]: ...

    def synthesize(self, agent: str, text: str) -> tuple[np.ndarray, int]: ...

    def stream(self, agent: str, text: str) -> Iterator[np.ndarray]: ...


class SpeakRequest(BaseModel):
    agent: str = Field(description="Agent id from GET /v1/agents, for example 'sage'")
    text: str = Field(min_length=1, max_length=config.MAX_CHARS)


class RateLimiter:
    """At most `limit` requests per client in any 60 second window."""

    def __init__(self, limit: int):
        self.limit = limit
        self.hits = defaultdict(deque)

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        window = self.hits[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.limit:
            return False
        window.append(now)
        return True


async def from_thread(chunks: Iterator[np.ndarray], seconds: float) -> AsyncIterator[np.ndarray]:
    """Runs a blocking generator in its own thread, so a slow or vanished listener never holds the engine.

    Raises TimeoutError when the next chunk is not there `seconds` after the start.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    queue: asyncio.Queue = asyncio.Queue()  # unbounded, but one request is at most MAX_CHARS of speech
    stop = threading.Event()

    def send(item):
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # the server is shutting down
            stop.set()

    def produce():
        try:
            with closing(chunks):
                for chunk in chunks:
                    if stop.is_set():
                        return
                    send(chunk)
            send(None)
        except Exception as error:  # noqa: BLE001 - raised again in the request
            send(error)

    threading.Thread(target=produce, daemon=True).start()
    try:
        while True:
            # what is already generated is delivered however slowly the listener reads
            item = queue.get_nowait() if not queue.empty() else await asyncio.wait_for(
                queue.get(), deadline - loop.time()
            )
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()


def create_app(engine: Engine, quality: dict[str, dict] | None = None) -> FastAPI:
    app = FastAPI(
        title="Valorant Voice AI",
        description="Unofficial, non-commercial fan project. Not affiliated with Riot Games.",
        version="0.1.0",
    )
    limiter = RateLimiter(config.RATE_LIMIT_PER_MINUTE)
    measured = load_quality() if quality is None else quality

    @app.get("/health")
    def health():
        return {"status": "ok", "agents_ready": len(engine.available_agents())}

    @app.get("/v1/agents")
    def agents():
        ready = set(engine.available_agents())
        return [
            {"id": slug, "name": name, "ready": slug in ready, "strategy": "zero-shot", "quality": measured.get(slug)}
            for slug, name in AGENTS.items()
        ]

    def check(body: SpeakRequest, request: Request):
        if body.agent not in AGENTS:
            raise HTTPException(status_code=404, detail=f"Unknown agent '{body.agent}'")
        if body.agent not in engine.available_agents():
            raise HTTPException(status_code=409, detail=f"No voice data is loaded for {AGENTS[body.agent]}")
        if not limiter.allow(request.client.host if request.client else "unknown"):
            raise HTTPException(status_code=429, detail="Too many requests, try again in a minute")
        if is_blocked(body.text):
            raise HTTPException(status_code=422, detail="This text is not allowed")

    wav_response = {200: {"content": {"audio/wav": {}}}}

    @app.post("/v1/speak", response_class=Response, responses=wav_response)
    async def speak(body: SpeakRequest, request: Request):
        check(body, request)
        try:
            samples, rate = await asyncio.wait_for(
                asyncio.to_thread(engine.synthesize, body.agent, body.text), config.REQUEST_TIMEOUT_SECONDS
            )
        except TimeoutError:
            raise HTTPException(status_code=504, detail=TOO_SLOW)
        return Response(encode_wav(samples, rate), media_type="audio/wav", headers=AI_HEADER)

    @app.post("/v1/speak/stream", response_class=StreamingResponse, responses=wav_response)
    async def speak_stream(body: SpeakRequest, request: Request):
        """The same speech as /v1/speak, sent while it is generated: a WAV of unknown length."""
        check(body, request)
        chunks = from_thread(watermark_stream(engine.stream(body.agent, body.text)), config.REQUEST_TIMEOUT_SECONDS)
        try:
            first = await anext(chunks)  # before the 200, so a failure still gets its own status
        except TimeoutError:
            raise HTTPException(status_code=504, detail=TOO_SLOW)

        async def wav():
            yield wav_stream_header(OUTPUT_RATE) + to_pcm16(first)
            async for chunk in chunks:
                yield to_pcm16(chunk)

        return StreamingResponse(wav(), media_type="audio/wav", headers=AI_HEADER)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC_DIR / "index.html")

    return app
