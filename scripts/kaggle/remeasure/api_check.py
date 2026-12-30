"""Calls the API with the real model: the page, the agent list, and speech both whole and streamed."""

import json
import sys
import time

sys.path.insert(0, ".")

from fastapi.testclient import TestClient

from valorant_voice.serve.api import create_app
from valorant_voice.tts.engine import XttsEngine

TEXT = "Rotate to B, I will hold the smoke for you."

client = TestClient(create_app(XttsEngine()))
agents = client.get("/v1/agents").json()
report = {
    "page": client.get("/").status_code,
    "health": client.get("/health").json(),
    "agents_ready": sum(a["ready"] for a in agents),
    "agents_with_numbers": sum(a["quality"] is not None for a in agents),
    "speak": [],
}
for agent in ("sage", "jett", "omen"):
    for route in ("/v1/speak", "/v1/speak/stream"):
        started = time.perf_counter()
        response = client.post(route, json={"agent": agent, "text": TEXT})
        report["speak"].append({"agent": agent, "route": route, "status": response.status_code,
                                "bytes": len(response.content), "seconds": round(time.perf_counter() - started, 2),
                                "ai_header": response.headers.get("x-generated-audio")})
with open("api-check.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
print(json.dumps(report))
