from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from archipelago_logging.ids import check_run_id


class RunRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "run_id": "run-20261031T120000Z-1a2b3c4d",
                    "preset": "DE_Sphere",
                    "overrides": {"evaluation_budget": 5000, "termination.stagnation_generations": 40, "seed": 42},
                }
            ],
        },
    )

    run_id: str = Field(description="run-YYYYMMDDTHHMMSSZ-xxxxxxxx: the UTC time and 8 lowercase hex digits.")
    preset: str
    overrides: dict[str, Any] = Field(default={}, description="Keys from GET /presets. A missing key keeps the preset's value.")

    @field_validator("run_id")
    @classmethod
    def _run_id_shape(cls, run_id: str) -> str:
        return check_run_id(run_id)


class RunView(BaseModel):
    run_id: str
    state: Literal["queued", "running", "finished", "failed", "cancelled"]
    error: str | None = Field(description="Why the run failed. Null in every other state.")


class ErrorBody(BaseModel):
    error: str


class PresetView(BaseModel):
    preset: str
    algorithm: str
    benchmark: str
    description: str
    defaults: dict[str, Any] = Field(description="The preset's value for every override key except seed.")


class PresetsView(BaseModel):
    overrides: dict[str, dict[str, Any]] = Field(description="The type and limits of each key a run may override.")
    presets: list[PresetView]


class HealthView(BaseModel):
    status: Literal["ok", "unavailable"]
    error: str | None = None
