from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _optional_non_negative_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or null")
    return value


@dataclass(frozen=True)
class Step:
    action: str
    valid: bool | None = None
    observation: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    guidance_tokens: int | None = None
    error: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "Step":
        if not isinstance(data, dict):
            raise ValueError("each step must be an object")
        action = data.get("action")
        if not isinstance(action, str) or not action.strip():
            raise ValueError("step.action must be a non-empty string")
        valid = data.get("valid")
        if valid is not None and not isinstance(valid, bool):
            raise ValueError("step.valid must be true, false, or null")
        observation = data.get("observation")
        if observation is not None and not isinstance(observation, str):
            raise ValueError("step.observation must be a string or null")
        error = data.get("error")
        if error is not None and not isinstance(error, str):
            raise ValueError("step.error must be a string or null")
        return cls(
            action=action.strip(),
            valid=valid,
            observation=observation,
            prompt_tokens=_optional_non_negative_int(
                data.get("prompt_tokens"), "step.prompt_tokens"
            ),
            completion_tokens=_optional_non_negative_int(
                data.get("completion_tokens"), "step.completion_tokens"
            ),
            guidance_tokens=_optional_non_negative_int(
                data.get("guidance_tokens"), "step.guidance_tokens"
            ),
            error=error,
        )


@dataclass(frozen=True)
class Episode:
    episode_id: str
    task_id: str
    method: str
    domain: str
    steps: tuple[Step, ...]
    success: bool | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "Episode":
        if not isinstance(data, dict):
            raise ValueError("each episode must be an object")
        for name in ("episode_id", "task_id", "method", "domain"):
            if not isinstance(data.get(name), str) or not data[name].strip():
                raise ValueError(f"{name} must be a non-empty string")
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("steps must be a non-empty list")
        success = data.get("success")
        if success is not None and not isinstance(success, bool):
            raise ValueError("success must be true, false, or null")
        score = data.get("score")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("score must be a number or null")
            score = float(score)
            if not 0.0 <= score <= 1.0:
                raise ValueError("score must be between 0 and 1")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        return cls(
            episode_id=data["episode_id"].strip(),
            task_id=data["task_id"].strip(),
            method=data["method"].strip(),
            domain=data["domain"].strip(),
            steps=tuple(Step.from_dict(step) for step in raw_steps),
            success=success,
            score=score,
            metadata=dict(metadata),
        )
