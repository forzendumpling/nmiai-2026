# NMiAI 2026 — Grocery Bot

Bot for the NM i AI 2026 Grocery Bot Challenge.

## How to run

```bash
pip install websockets
python bot.py "wss://game.ainm.no/ws?token=YOUR_TOKEN"
```

Get a token at app.ainm.no/challenge → click Play on a map.

## Algorithm

- **A\* pathfinding** with Manhattan heuristic
- **TSP brute-force** item ordering (all permutations for ≤3 items)
- **Batch pickup** — fills all 3 inventory slots before delivering
- **Pre-picking** — picks up preview order items with remaining inventory slots

## License

MIT
