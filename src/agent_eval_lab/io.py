from __future__ import annotations

import json
from pathlib import Path

from .models import Episode


class TrajectoryFormatError(ValueError):
    pass


def load_jsonl(path: str | Path) -> list[Episode]:
    episodes: list[Episode] = []
    seen_ids: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                episode = Episode.from_dict(data)
            except (json.JSONDecodeError, ValueError) as exc:
                raise TrajectoryFormatError(
                    f"{path}:{line_number}: {exc}"
                ) from exc
            if episode.episode_id in seen_ids:
                raise TrajectoryFormatError(
                    f"{path}:{line_number}: duplicate episode_id "
                    f"{episode.episode_id!r}"
                )
            seen_ids.add(episode.episode_id)
            episodes.append(episode)
    if not episodes:
        raise TrajectoryFormatError(f"{path}: no episodes found")
    return episodes
