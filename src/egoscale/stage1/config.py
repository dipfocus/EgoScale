from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class QCThresholds:
    min_camera_tracked_ratio: float = 0.85
    min_primary_hand_confidence: float = 0.70
    max_consecutive_missing_frames: int = 15


@dataclass(slots=True)
class DecodeConfig:
    write_frames: bool = True
    keep_original_resolution: bool = True
    target_width: int | None = None
    target_height: int | None = None


@dataclass(slots=True)
class Stage1Config:
    artifacts_root: Path = Path("artifacts/stage1")
    processing_version: str = "stage1.v0"
    sample_strategy: str = "full_fps"
    overwrite: bool = False
    skip_if_completed: bool = True
    min_duration_sec: float = 1.0
    min_width: int = 64
    min_height: int = 64
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    qc: QCThresholds = field(default_factory=QCThresholds)

    def resolved_artifacts_root(self) -> Path:
        return self.artifacts_root.expanduser().resolve()
