"""Request and response models for the runner API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from archipelago_logging.ids import check_run_id

from .presets import OVERRIDES

EXAMPLE_RUN_ID = "run-20261031T120000Z-1a2b3c4d"


class RunRequest(BaseModel):
    """The body of `POST /runs`: a preset, and at most the published overrides."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "run_id": EXAMPLE_RUN_ID,
                    "preset": "DE_Sphere",
                    "overrides": {"evaluation_budget": 5000, "termination.stagnation_generations": 40, "seed": 42},
                }
            ]
        },
    )

    run_id: str = Field(
        description="Minted by the backend as run-YYYYMMDDTHHMMSSZ-xxxxxxxx (UTC timestamp, 8 "
        "lowercase hex digits) and used verbatim in every record, container and the stream key."
    )
    preset: str = Field(description="A preset name from GET /presets.")
    overrides: dict[str, Any] = Field(
        default={},
        description="Optional. Dotted keys from GET /presets `overrides`, each within its bounds and "
        "of the exact JSON type; a key left out takes the preset's default. "
        "termination.stagnation_generations sets the number of consecutive generations without "
        "improvement before an island stops; 0 disables stagnation stopping.",
    )

    @field_validator("run_id")
    @classmethod
    def _run_id_shape(cls, run_id: str) -> str:
        return check_run_id(run_id)


class RunView(BaseModel):
    """A run, as every endpoint about one answers."""

    run_id: str = Field(description="The run's id, as given to POST /runs.", examples=[EXAMPLE_RUN_ID])
    state: Literal["queued", "running", "finished", "failed", "cancelled"] = Field(
        description="queued: waiting for a slot. running: its containers are up and its records "
        "are streaming. finished: ended normally. failed: ended with an error, or stopped by the "
        "Runner's time limit. cancelled: cancelled through POST /runs/{run_id}/cancel."
    )
    error: str | None = Field(
        description="Why the run failed, in words fit to show a user; null unless state is failed. The same text as the stream's run_end.error.",
        examples=[None],
    )


class ErrorBody(BaseModel):
    """Every error response, whatever its status."""

    error: str = Field(description="What went wrong, in words fit to show a user.")


class PresetView(BaseModel):
    """One preset, with its value for every override key."""

    preset: str = Field(description="The name to send as `preset` in POST /runs.", examples=["DE_Sphere"])
    algorithm: str = Field(description="ga, de, pso, gp or es.", examples=["de"])
    benchmark: str = Field(description="The problem it solves.", examples=["sphere"])
    description: str = Field(description="What the preset runs, in a sentence.")
    defaults: dict[str, Any] = Field(
        description="The preset's value for every override key that has a default (all but seed), "
        "including termination.stagnation_generations: consecutive generations without improvement "
        "before an island stops; 0 disables stagnation stopping.",
        examples=[
            {
                "num_islands": 5,
                "evaluation_budget": 20000,
                "target_generations": 60,
                "termination.stagnation_generations": 20,
                "migration.enabled": True,
                "migration.topology": "ring",
                "migration.interval": 5,
                "migration.num_migrants": 3,
            }
        ],
    )


class PresetsView(BaseModel):
    """The presets, and every key a request may override with its bounds."""

    overrides: dict[str, dict[str, Any]] = Field(
        description="Each override key's type (int, bool or choice) and its bounds: min, max, choices; "
        "a bound with no limit is left out, and optional: true marks a key with no default.",
        examples=[OVERRIDES],
    )
    presets: list[PresetView] = Field(description="Every preset, in name order.")


class HealthView(BaseModel):
    """Whether the Runner can serve runs."""

    status: Literal["ok", "unavailable"] = Field(description="ok, or unavailable when Redis cannot be reached.")
    error: str | None = Field(default=None, description="Why not; present only when unavailable.")
