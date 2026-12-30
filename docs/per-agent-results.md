# Per-agent results, zero-shot

Measured 2026-12-30 on Kaggle, `results/2026-12-30-xtts-v2-picked-clips.json`: base XTTS-v2, no fine-tune, each agent conditioned on three of its own training clips, picked on the development split, scored on every held-out line of that agent (140 lines, 26 agents). Speaker similarity is ECAPA-TDNN cosine (higher is better), word error rate is what Whisper hears in the output (lower is better).

This is the strategy the service uses for every agent: eight fine-tunes (see the README) did not beat it, so no agent is served from a trained checkpoint. Agents marked thin have fewer than 5 held-out lines, so their row is mostly noise. Miks, Veto and Waylay are in the agent list but have no lines in the public dataset, so they are not served.

Regenerate with `python -m valorant_voice agent-table`.

| agent | held-out lines | speaker similarity | word error rate | real-time factor |
|---|---|---|---|---|
| Phoenix | 6 | 0.303 | 0.076 | 0.46 |
| Fade | 5 | 0.333 | 0.000 | 0.48 |
| Astra | 4 (thin) | 0.334 | 0.172 | 0.46 |
| Gekko | 4 (thin) | 0.338 | 0.042 | 0.48 |
| Viper | 2 (thin) | 0.338 | 0.045 | 0.47 |
| Breach | 3 (thin) | 0.343 | 0.056 | 0.48 |
| Deadlock | 6 | 0.362 | 0.037 | 0.48 |
| Tejo | 4 (thin) | 0.369 | 0.233 | 0.47 |
| Skye | 5 | 0.374 | 0.000 | 0.46 |
| Sova | 7 | 0.385 | 0.021 | 0.47 |
| Raze | 5 | 0.386 | 0.102 | 0.46 |
| Harbor | 5 | 0.394 | 0.071 | 0.48 |
| Sage | 5 | 0.400 | 0.033 | 0.47 |
| Neon | 5 | 0.411 | 0.000 | 0.47 |
| Jett | 5 | 0.411 | 0.058 | 0.48 |
| Omen | 7 | 0.433 | 0.026 | 0.47 |
| Clove | 8 | 0.434 | 0.070 | 0.47 |
| Reyna | 4 (thin) | 0.459 | 0.042 | 0.47 |
| Vyse | 9 | 0.471 | 0.045 | 0.47 |
| Killjoy | 6 | 0.473 | 0.051 | 0.46 |
| Chamber | 6 | 0.481 | 0.017 | 0.48 |
| KAY/O | 8 | 0.485 | 0.076 | 0.48 |
| Brimstone | 3 (thin) | 0.503 | 0.195 | 0.48 |
| Yoru | 7 | 0.512 | 0.026 | 0.48 |
| Cypher | 8 | 0.546 | 0.099 | 0.46 |
| Iso | 3 (thin) | 0.588 | 0.048 | 0.47 |
| **all 26** | 140 | 0.418 | 0.063 | 0.47 |
