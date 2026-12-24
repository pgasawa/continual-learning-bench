# RIKA System Adapter

[RIKA](https://github.com/RunRiotComeOn/RIKA) is a zero-dependency continual learning memory system that distills trajectory feedback into typed atomic claims (factual, procedural, conceptual, metacognitive), links them in a semantic relation graph (`Equivalent`, `Specialize`, `Generalize`, `Contradict`, `Overlap`), accumulates bounded evidence across episodes, and forgets refuted or stale claims.

## Installation

```bash
uv sync --extra rika
# or install directly:
pip install git+https://github.com/RunRiotComeOn/RIKA.git
```

## Running Evaluation

```bash
export OPENROUTER_API_KEY="..."

clbench run-all \
  --name rika-gemini-3-flash \
  --system rika \
  --system.model google/gemini-3-flash-preview \
  --system.provider openrouter \
  --system.reasoning-effort high
```
