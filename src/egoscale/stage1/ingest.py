from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

from .config import Stage1Config
from .schemas import ClipMetadata, VideoProbe
from .utils import build_input_fingerprint, stable_clip_id, utcnow_iso


@dataclass(slots=True)
class ClipSpec:
    video_path: Path
    clip_id: str | None = None
    dataset_name: str | None = None
    task_label: str | None = None
    language_label: str | None = None
    capture_batch: str | None = None
    probe: VideoProbe | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ClipSpec":
        known_keys = {
            "video_path",
            "clip_id",
            "dataset_name",
            "task_label",
            "language_label",
            "capture_batch",
            "probe",
        }
        probe_payload = payload.get("probe")
        probe = VideoProbe.from_dict(probe_payload) if isinstance(probe_payload, dict) else None
        return cls(
            video_path=Path(payload["video_path"]),
            clip_id=payload.get("clip_id"),
            dataset_name=payload.get("dataset_name"),
            task_label=payload.get("task_label"),
            language_label=payload.get("language_label"),
            capture_batch=payload.get("capture_batch"),
            probe=probe,
            extra={key: value for key, value in payload.items() if key not in known_keys},
        )


@dataclass(slots=True)
class IngestedClip:
    spec: ClipSpec
    metadata: ClipMetadata
    artifact_dir: Path


class MetadataReader(Protocol):
    def read(self, video_path: Path, spec: ClipSpec) -> VideoProbe:
        ...


class FfprobeMetadataReader:
    def __init__(self, binary: str = "ffprobe") -> None:
        self.binary = binary

    def read(self, video_path: Path, spec: ClipSpec) -> VideoProbe:
        command = [
            self.binary,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name,avg_frame_rate,nb_frames,duration:format=duration",
            "-of",
            "json",
            str(video_path),
        ]
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)
        streams = payload.get("streams", [])
        if not streams:
            raise ValueError(f"No video stream found in {video_path}")
        stream = streams[0]
        fps = self._parse_frame_rate(stream.get("avg_frame_rate"))
        duration_sec = self._parse_duration(stream.get("duration")) or self._parse_duration(
            payload.get("format", {}).get("duration")
        )
        num_frames = self._parse_num_frames(stream.get("nb_frames"))
        if num_frames is None:
            if duration_sec is None:
                raise ValueError(f"Unable to determine frame count for {video_path}")
            num_frames = max(1, round(duration_sec * fps))
        if duration_sec is None:
            duration_sec = num_frames / fps
        return VideoProbe(
            fps=fps,
            num_frames=num_frames,
            duration_sec=duration_sec,
            width=int(stream["width"]),
            height=int(stream["height"]),
            codec_name=stream.get("codec_name"),
        )

    @staticmethod
    def _parse_frame_rate(raw: str | None) -> float:
        if not raw or raw == "0/0":
            raise ValueError("Invalid frame rate from ffprobe")
        return float(Fraction(raw))

    @staticmethod
    def _parse_num_frames(raw: str | None) -> int | None:
        if not raw or raw == "N/A":
            return None
        return int(raw)

    @staticmethod
    def _parse_duration(raw: str | None) -> float | None:
        if not raw or raw == "N/A":
            return None
        return float(raw)


class Stage1Ingestor:
    def __init__(self, metadata_reader: MetadataReader) -> None:
        self.metadata_reader = metadata_reader

    def prepare(self, spec: ClipSpec, config: Stage1Config) -> IngestedClip:
        video_path = spec.video_path.expanduser().resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video does not exist: {video_path}")
        if not video_path.is_file():
            raise ValueError(f"Video path is not a file: {video_path}")

        probe = self.metadata_reader.read(video_path, spec)
        self._validate_probe(video_path, probe, config)

        clip_id = stable_clip_id(video_path, spec.clip_id)
        metadata = ClipMetadata(
            clip_id=clip_id,
            video_path=str(video_path),
            input_fingerprint=build_input_fingerprint(video_path),
            fps=probe.fps,
            num_frames=probe.num_frames,
            duration_sec=probe.duration_sec,
            width=probe.width,
            height=probe.height,
            codec_name=probe.codec_name,
            dataset_name=spec.dataset_name,
            task_label=spec.task_label,
            language_label=spec.language_label,
            capture_batch=spec.capture_batch,
            sample_strategy=config.sample_strategy,
            processing_version=config.processing_version,
            created_at_utc=utcnow_iso(),
            extra=dict(spec.extra),
        )
        artifact_dir = config.resolved_artifacts_root() / clip_id
        return IngestedClip(spec=spec, metadata=metadata, artifact_dir=artifact_dir)

    @staticmethod
    def _validate_probe(video_path: Path, probe: VideoProbe, config: Stage1Config) -> None:
        errors: list[str] = []
        if probe.duration_sec < config.min_duration_sec:
            errors.append(
                f"duration_sec={probe.duration_sec:.3f} < min_duration_sec={config.min_duration_sec:.3f}"
            )
        if probe.width < config.min_width or probe.height < config.min_height:
            errors.append(
                f"resolution={probe.width}x{probe.height} below minimum "
                f"{config.min_width}x{config.min_height}"
            )
        if probe.fps <= 0:
            errors.append(f"invalid fps={probe.fps}")
        if probe.num_frames <= 0:
            errors.append(f"invalid num_frames={probe.num_frames}")
        if errors:
            raise ValueError(f"Invalid video {video_path}: {'; '.join(errors)}")
