from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .config import Stage1Config
from .ingest import IngestedClip


@dataclass(slots=True, frozen=True)
class DecodedFrame:
    frame_id: int
    timestamp_sec: float
    image_path: Path
    width: int
    height: int

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_id": self.frame_id,
            "timestamp_sec": round(self.timestamp_sec, 6),
            "image_path": str(self.image_path),
            "width": self.width,
            "height": self.height,
        }


@dataclass(slots=True)
class DecodedClip:
    frames: tuple[DecodedFrame, ...]
    logs: tuple[str, ...]


class FrameDecoder(Protocol):
    def decode(self, clip: IngestedClip, config: Stage1Config) -> DecodedClip:
        ...


class FFmpegFrameDecoder:
    def __init__(self, binary: str = "ffmpeg") -> None:
        self.binary = binary

    def decode(self, clip: IngestedClip, config: Stage1Config) -> DecodedClip:
        frames_dir = clip.artifact_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale_frame in frames_dir.glob("*.jpg"):
            stale_frame.unlink()

        if config.decode.write_frames:
            frame_pattern = frames_dir / "%06d.jpg"
            command = [
                self.binary,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                clip.metadata.video_path,
                "-vsync",
                "0",
                "-start_number",
                "0",
            ]
            scale_filter = self._build_scale_filter(config)
            if scale_filter:
                command.extend(["-vf", scale_filter])
            command.extend(["-q:v", "2", str(frame_pattern)])
            subprocess.run(command, check=True, capture_output=True, text=True)

        frame_paths = tuple(sorted(frames_dir.glob("*.jpg")))
        num_frames = len(frame_paths) if frame_paths else clip.metadata.num_frames
        width, height = self._output_dimensions(clip, config)
        frames = tuple(
            DecodedFrame(
                frame_id=frame_id,
                timestamp_sec=round(frame_id / clip.metadata.fps, 6),
                image_path=frame_paths[frame_id]
                if frame_id < len(frame_paths)
                else frames_dir / f"{frame_id:06d}.jpg",
                width=width,
                height=height,
            )
            for frame_id in range(num_frames)
        )
        logs = [
            f"decoder=ffmpeg",
            f"source={clip.metadata.video_path}",
            f"frames_dir={frames_dir}",
            f"decoded_frames={num_frames}",
        ]
        if num_frames != clip.metadata.num_frames:
            logs.append(
                f"frame_count_mismatch probe={clip.metadata.num_frames} decoded={num_frames}"
            )
        return DecodedClip(frames=frames, logs=tuple(logs))

    @staticmethod
    def _output_dimensions(clip: IngestedClip, config: Stage1Config) -> tuple[int, int]:
        if config.decode.keep_original_resolution:
            return clip.metadata.width, clip.metadata.height
        width = config.decode.target_width or clip.metadata.width
        height = config.decode.target_height or clip.metadata.height
        return width, height

    @staticmethod
    def _build_scale_filter(config: Stage1Config) -> str | None:
        if config.decode.keep_original_resolution:
            return None
        if config.decode.target_width is None or config.decode.target_height is None:
            return None
        return (
            f"scale=w={config.decode.target_width}:h={config.decode.target_height}:"
            "force_original_aspect_ratio=decrease"
        )
