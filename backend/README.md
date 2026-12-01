# SkyEye backend

FastAPI service, captioning/indexing pipeline, LangChain analyst agent, and the `skyeye` CLI.

See the [root README](../README.md) for architecture, setup, configuration, and usage.

Quick start:

```bash
uv sync
cp .env.example .env        # add at least one LLM provider key
uv run uvicorn src.app.app:app --app-dir src --host 0.0.0.0 --port 8000 --workers 1
```

Tests:

```bash
uv run python -m unittest discover -s tests -v
```

CLI:

```bash
uv run skyeye --help
```
