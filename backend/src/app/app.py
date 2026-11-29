"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from .router import router

app = FastAPI(title="Drone Security Analyst")
app.include_router(router)
