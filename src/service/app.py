from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse

from archipelago_logging.version import HARNESS_VERSION
from orchestrator.settings import ServiceSettings

from .presets import OVERRIDES, InvalidRequest, canonical_request, load_presets
from .run_queue import BrokerUnavailable, Conflict, RunQueue
from .schemas import ErrorBody, HealthView, PresetsView, RunRequest, RunView


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def _validation_message(exc: RequestValidationError) -> str:
    parts = []
    for item in exc.errors():
        if item["type"] == "json_invalid":
            return "the request body is not valid JSON"
        if tuple(item["loc"]) == ("body",):
            return "the request body must be a JSON object with run_id, preset and overrides"
        location = ".".join(str(part) for part in item["loc"] if part != "body")
        message = str(item["msg"]).removeprefix("Value error, ")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or "the request body is not valid"


def create_app(settings: ServiceSettings) -> FastAPI:
    presets = load_presets()
    queue = RunQueue(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        queue.start()
        try:
            yield
        finally:
            queue.stop()

    app = FastAPI(
        title="Archipelago Runner",
        version=HARNESS_VERSION,
        description="Private API the Archipelago backend uses to start, poll and cancel runs.",
        lifespan=lifespan,
        redoc_url=None,
    )
    app.state.queue = queue
    unknown_run = {"model": ErrorBody, "description": "No such run. Treat it as failed."}
    state_unknown = {"model": ErrorBody, "description": "Redis is unreachable, so the run's state is unknown. Retry."}

    @app.exception_handler(RequestValidationError)
    async def _invalid_body(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, _validation_message(exc))

    @app.get("/presets", response_model=PresetsView, tags=["presets"], summary="List the presets")
    def get_presets() -> dict[str, Any]:
        return {"overrides": OVERRIDES, "presets": [preset.describe() for preset in presets.values()]}

    @app.post(
        "/runs",
        status_code=202,
        response_model=RunView,
        tags=["runs"],
        summary="Start a run",
        description="Repeating a request with the same run_id returns that run and starts nothing.",
        responses={
            202: {"description": "Queued, or running if a slot was free."},
            409: {"model": ErrorBody, "description": "The run_id was used with other settings, or its stream already has records."},
            422: {"model": ErrorBody, "description": "The request is malformed or the settings cannot run together."},
            503: {"model": ErrorBody, "description": "Redis is unreachable. Nothing was started, so retry with the same run_id."},
        },
    )
    def post_run(body: RunRequest) -> Any:
        preset = presets.get(body.preset)
        if preset is None:
            return _error(422, f"unknown preset {body.preset!r}; known presets: {', '.join(presets)}")
        try:
            config = preset.build(body.run_id, body.overrides)
        except InvalidRequest as exc:
            return _error(422, str(exc))
        needed = config.num_islands + 1
        if needed > settings.max_containers:
            return _error(
                422,
                f"the run needs {needed} containers (a master and {config.num_islands} islands), "
                f"more than the Runner's limit of {settings.max_containers}",
            )
        try:
            return queue.submit(body.run_id, canonical_request(body.preset, body.overrides), config)
        except Conflict as exc:
            return _error(409, str(exc))
        except BrokerUnavailable as exc:
            return _error(503, f"{exc}; nothing was started, so retrying with the same run_id is safe")

    @app.get(
        "/runs/{run_id}",
        response_model=RunView,
        tags=["runs"],
        summary="Get a run",
        responses={404: unknown_run, 503: state_unknown},
    )
    def get_run(run_id: str) -> Any:
        try:
            view = queue.get(run_id)
        except BrokerUnavailable as exc:
            return _error(503, str(exc))
        return view if view is not None else _error(404, f"unknown run {run_id!r}")

    @app.post(
        "/runs/{run_id}/cancel",
        response_model=RunView,
        tags=["runs"],
        summary="Cancel a run",
        responses={
            200: {"description": "The run was still queued and is now cancelled, or it had already ended."},
            202: {"model": RunView, "description": "The run is winding down and stays running until its islands stop."},
            404: unknown_run,
            503: state_unknown,
        },
    )
    def cancel_run(run_id: str) -> Any:
        try:
            outcome = queue.cancel(run_id)
        except BrokerUnavailable as exc:
            return _error(503, str(exc))
        if outcome is None:
            return _error(404, f"unknown run {run_id!r}")
        status, view = outcome
        return JSONResponse(status_code=status, content=view)

    @app.get(
        "/health",
        response_model=HealthView,
        response_model_exclude_none=True,
        tags=["health"],
        summary="Check that Redis is reachable",
        responses={503: {"model": HealthView, "description": "Redis is unreachable."}},
    )
    def health() -> Any:
        problem = queue.redis_reachable()
        if problem is not None:
            return JSONResponse(status_code=503, content={"status": "unavailable", "error": problem})
        return {"status": "ok"}

    # FastAPI documents a 422 for path parameters, but a run id in the path is never validated.
    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
            for operations in schema["paths"].values():
                for operation in operations.values():
                    automatic = operation["responses"].get("422", {})
                    if "HTTPValidationError" in str(automatic):
                        del operation["responses"]["422"]
            for unused in ("HTTPValidationError", "ValidationError"):
                schema["components"]["schemas"].pop(unused, None)
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi
    return app
